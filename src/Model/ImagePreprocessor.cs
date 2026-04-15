namespace IgnisCore.Model;

/// <summary>
/// Gemma 4 image preprocessor.
/// Handles aspect-ratio-preserving resize, rescale, patchification, and position ID generation.
/// Matches HuggingFace Gemma4ImageProcessor behavior.
/// </summary>
public static class ImagePreprocessor
{
    /// <summary>
    /// Full preprocessing pipeline: load BMP → resize → rescale → patchify.
    /// </summary>
    public static ImageData Preprocess(string imagePath, int patchSize, int poolKernel, int maxSoftTokens)
    {
        var (rgb, width, height) = LoadBmp(imagePath);
        return PreprocessRgb(rgb, width, height, patchSize, poolKernel, maxSoftTokens);
    }

    /// <summary>
    /// Preprocess raw RGB byte data [height * width * 3] in row-major (Y, X, C) order.
    /// Returns patch pixels in [0,1], position IDs, and grid metadata.
    /// </summary>
    public static ImageData PreprocessRgb(ReadOnlySpan<byte> rgbPixels, int width, int height,
        int patchSize, int poolKernel, int maxSoftTokens)
    {
        int maxPatches = maxSoftTokens * poolKernel * poolKernel;
        var (targetH, targetW) = GetAspectRatioPreservingSize(height, width, patchSize, maxPatches, poolKernel);

        // Bilinear resize and rescale [0,255] → [0,1]
        float[] resized = BilinearResize(rgbPixels, width, height, targetW, targetH);

        int patchH = targetH / patchSize;
        int patchW = targetW / patchSize;
        int numPatches = patchH * patchW;

        // Patchify: [num_patches, patch_size * patch_size * 3]
        float[] patches = Patchify(resized, targetW, targetH, patchSize);

        // Position IDs: [num_patches, 2] flattened as (x, y) pairs
        int[] posIds = ComputePositionIds(patchH, patchW);

        int numSoftTokens = numPatches / (poolKernel * poolKernel);
        int gridWidthPooled = patchW / poolKernel;

        return new ImageData(patches, posIds, numPatches, numSoftTokens, gridWidthPooled,
            targetW, targetH, patchW, patchH);
    }

    /// <summary>
    /// Compute target resolution preserving aspect ratio within patch budget.
    /// Port of HuggingFace get_aspect_ratio_preserving_size().
    /// </summary>
    public static (int height, int width) GetAspectRatioPreservingSize(
        int height, int width, int patchSize, int maxPatches, int poolKernel)
    {
        long totalPx = (long)height * width;
        long targetPx = (long)maxPatches * patchSize * patchSize;
        double factor = Math.Sqrt((double)targetPx / totalPx);
        double idealH = factor * height;
        double idealW = factor * width;
        int sideMult = poolKernel * patchSize;

        int targetH = (int)Math.Floor(idealH / sideMult) * sideMult;
        int targetW = (int)Math.Floor(idealW / sideMult) * sideMult;

        int maxSideLength = (maxPatches / (poolKernel * poolKernel)) * sideMult;

        if (targetH == 0 && targetW == 0)
            throw new ArgumentException(
                $"Image {height}x{width} too small. Dimensions must be divisible by {sideMult}.");

        if (targetH == 0)
        {
            targetH = sideMult;
            targetW = Math.Min((int)Math.Floor((double)width / height) * sideMult, maxSideLength);
        }
        else if (targetW == 0)
        {
            targetW = sideMult;
            targetH = Math.Min((int)Math.Floor((double)height / width) * sideMult, maxSideLength);
        }

        if ((long)targetH * targetW > targetPx)
            throw new ArgumentException(
                $"Resize [{height}x{width}] to [{targetH}x{targetW}] exceeds {maxPatches} patches.");

        return (targetH, targetW);
    }

    /// <summary>
    /// Bilinear interpolation resize. Input: byte RGB [H*W*3], output: float [dstH*dstW*3] in [0,1].
    /// </summary>
    private static float[] BilinearResize(ReadOnlySpan<byte> rgb, int srcW, int srcH, int dstW, int dstH)
    {
        float[] result = new float[dstH * dstW * 3];
        float scaleX = (float)srcW / dstW;
        float scaleY = (float)srcH / dstH;

        for (int y = 0; y < dstH; y++)
        {
            float srcY = (y + 0.5f) * scaleY - 0.5f;
            int y0 = Math.Max(0, (int)MathF.Floor(srcY));
            int y1 = Math.Min(srcH - 1, y0 + 1);
            float fy = srcY - y0;

            for (int x = 0; x < dstW; x++)
            {
                float srcX = (x + 0.5f) * scaleX - 0.5f;
                int x0 = Math.Max(0, (int)MathF.Floor(srcX));
                int x1 = Math.Min(srcW - 1, x0 + 1);
                float fx = srcX - x0;

                int i00 = (y0 * srcW + x0) * 3;
                int i10 = (y0 * srcW + x1) * 3;
                int i01 = (y1 * srcW + x0) * 3;
                int i11 = (y1 * srcW + x1) * 3;

                for (int c = 0; c < 3; c++)
                {
                    float top = rgb[i00 + c] + (rgb[i10 + c] - rgb[i00 + c]) * fx;
                    float bot = rgb[i01 + c] + (rgb[i11 + c] - rgb[i01 + c]) * fx;
                    result[(y * dstW + x) * 3 + c] = (top + (bot - top) * fy) / 255.0f;
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Extract patches from resized image.
    /// Input: float[H*W*3] row-major (Y,X,C), [0,1].
    /// Output: float[num_patches * 768] in HF order (patch_row, patch_col, dy, dx, C).
    /// Matches HuggingFace convert_image_to_patches() with numpy transpose(1,3,2,4,0).
    /// </summary>
    private static float[] Patchify(float[] pixels, int width, int height, int patchSize)
    {
        int patchH = height / patchSize;
        int patchW = width / patchSize;
        int channels = 3;
        int patchPixels = patchSize * patchSize * channels;

        float[] patches = new float[patchH * patchW * patchPixels];

        for (int py = 0; py < patchH; py++)
        {
            for (int px = 0; px < patchW; px++)
            {
                int patchIdx = py * patchW + px;
                int dstBase = patchIdx * patchPixels;

                for (int dy = 0; dy < patchSize; dy++)
                {
                    int srcY = py * patchSize + dy;
                    for (int dx = 0; dx < patchSize; dx++)
                    {
                        int srcX = px * patchSize + dx;
                        int srcOff = (srcY * width + srcX) * channels;
                        int dstOff = dstBase + (dy * patchSize + dx) * channels;

                        patches[dstOff + 0] = pixels[srcOff + 0];
                        patches[dstOff + 1] = pixels[srcOff + 1];
                        patches[dstOff + 2] = pixels[srcOff + 2];
                    }
                }
            }
        }

        return patches;
    }

    /// <summary>
    /// Compute 2D position IDs for patches.
    /// Output: int[num_patches * 2] flattened (x, y) pairs.
    /// Matches HF meshgrid(arange(patch_width), arange(patch_height), indexing="xy").
    /// </summary>
    private static int[] ComputePositionIds(int patchH, int patchW)
    {
        int[] ids = new int[patchH * patchW * 2];

        for (int py = 0; py < patchH; py++)
        {
            for (int px = 0; px < patchW; px++)
            {
                int idx = (py * patchW + px) * 2;
                ids[idx + 0] = px; // x = column
                ids[idx + 1] = py; // y = row
            }
        }

        return ids;
    }

    /// <summary>
    /// Load a 24-bit uncompressed BMP file.
    /// Returns raw RGB bytes [height * width * 3] in row-major (Y, X, C) order.
    /// </summary>
    public static (byte[] rgb, int width, int height) LoadBmp(string path)
    {
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);

        byte b0 = reader.ReadByte(), b1 = reader.ReadByte();
        if (b0 != (byte)'B' || b1 != (byte)'M')
            throw new FormatException("Not a BMP file.");

        reader.ReadInt32(); // file size
        reader.ReadInt32(); // reserved
        int dataOffset = reader.ReadInt32();

        int headerSize = reader.ReadInt32();
        int width = reader.ReadInt32();
        int height = reader.ReadInt32();
        reader.ReadInt16(); // color planes
        int bpp = reader.ReadInt16();

        if (bpp != 24 && bpp != 32)
            throw new FormatException($"Only 24/32-bit BMP supported, got {bpp}-bit.");

        int compression = reader.ReadInt32();
        if (compression != 0)
            throw new FormatException($"Only uncompressed BMP supported.");

        bool flipY = height > 0;
        height = Math.Abs(height);

        int bytesPerPixel = bpp / 8;
        int rowStride = ((width * bytesPerPixel + 3) / 4) * 4;

        byte[] rgb = new byte[width * height * 3];
        stream.Seek(dataOffset, SeekOrigin.Begin);

        byte[] rowBuf = new byte[rowStride];
        for (int y = 0; y < height; y++)
        {
            int destY = flipY ? (height - 1 - y) : y;
            stream.ReadExactly(rowBuf);
            for (int x = 0; x < width; x++)
            {
                int srcOff = x * bytesPerPixel;
                int dstOff = (destY * width + x) * 3;
                // BMP stores BGR(A)
                rgb[dstOff + 0] = rowBuf[srcOff + 2]; // R
                rgb[dstOff + 1] = rowBuf[srcOff + 1]; // G
                rgb[dstOff + 2] = rowBuf[srcOff + 0]; // B
            }
        }

        return (rgb, width, height);
    }
}

/// <summary>
/// Preprocessed image data ready for VisionEncoder.
/// </summary>
public readonly record struct ImageData(
    float[] PatchPixels,
    int[] PositionIds,
    int NumPatches,
    int NumSoftTokens,
    int GridWidthPooled,
    int ResizedWidth,
    int ResizedHeight,
    int PatchGridWidth,
    int PatchGridHeight);
