using System.Text.Json;
using System.Text.Json.Serialization;

namespace IgnisCore.Model;

/// <summary>
/// Gemma 4 E4B config.json의 모델 하이퍼파라미터.
/// </summary>
public sealed class ModelConfig
{
    [JsonPropertyName("hidden_size")]
    public int HiddenSize { get; init; }

    [JsonPropertyName("num_hidden_layers")]
    public int NumHiddenLayers { get; init; }

    [JsonPropertyName("num_attention_heads")]
    public int NumAttentionHeads { get; init; }

    [JsonPropertyName("num_key_value_heads")]
    public int NumKeyValueHeads { get; init; }

    [JsonPropertyName("head_dim")]
    public int HeadDim { get; init; }

    [JsonPropertyName("intermediate_size")]
    public int IntermediateSize { get; init; }

    [JsonPropertyName("vocab_size")]
    public int VocabSize { get; init; }

    [JsonPropertyName("max_position_embeddings")]
    public int MaxPositionEmbeddings { get; init; }

    [JsonPropertyName("rms_norm_eps")]
    public float RmsNormEps { get; init; }

    [JsonPropertyName("hidden_activation")]
    public string HiddenActivation { get; init; } = "gelu_pytorch_tanh";

    [JsonPropertyName("sliding_window")]
    public int SlidingWindow { get; init; }

    [JsonPropertyName("rope_theta")]
    public float RopeTheta { get; init; }

    /// <summary>
    /// Nested rope parameters per layer type (or flat object at root level).
    /// </summary>
    [JsonPropertyName("rope_parameters")]
    public JsonElement? RopeParametersRaw { get; init; }

    /// <summary>
    /// Resolved rope_theta for sliding attention.
    /// </summary>
    [JsonIgnore]
    public float SlidingRopeTheta => GetRopeTheta("sliding_attention", 10000.0f);

    /// <summary>
    /// Resolved rope_theta for full attention.
    /// </summary>
    [JsonIgnore]
    public float FullRopeTheta => GetRopeTheta("full_attention", 1_000_000f);

    /// <summary>
    /// Resolved partial_rotary_factor for full attention.
    /// </summary>
    [JsonIgnore]
    public float FullPartialRotaryFactor => GetRopeFloat("full_attention", "partial_rotary_factor", 0.25f);

    private float GetRopeTheta(string layerType, float defaultValue)
    {
        if (RopeParametersRaw is not { } raw) return RopeTheta > 0 ? RopeTheta : defaultValue;
        // Nested structure: { "sliding_attention": { "rope_theta": ... }, ... }
        if (raw.TryGetProperty(layerType, out var entry) &&
            entry.TryGetProperty("rope_theta", out var theta))
            return theta.GetSingle();
        // Flat structure: { "rope_theta": ... }
        if (raw.TryGetProperty("rope_theta", out var flatTheta))
            return flatTheta.GetSingle();
        return RopeTheta > 0 ? RopeTheta : defaultValue;
    }

    private float GetRopeFloat(string layerType, string prop, float defaultValue)
    {
        if (RopeParametersRaw is not { } raw) return defaultValue;
        if (raw.TryGetProperty(layerType, out var entry) &&
            entry.TryGetProperty(prop, out var val))
            return val.GetSingle();
        return defaultValue;
    }

    /// <summary>
    /// 레이어 타입 목록. "sliding_attention" 또는 "full_attention".
    /// </summary>
    [JsonPropertyName("layer_types")]
    public string[]? LayerTypes { get; init; }

    /// <summary>
    /// text_config로 감싸진 경우를 위한 내부 설정.
    /// </summary>
    [JsonPropertyName("text_config")]
    public ModelConfig? TextConfig { get; init; }

    /// <summary>
    /// Global attention의 head_dim (full_attention 레이어용).
    /// config에 명시되지 않은 경우 head_dim의 2배를 기본값으로 사용.
    /// </summary>
    [JsonPropertyName("global_head_dim")]
    public int? GlobalHeadDim { get; init; }

    /// <summary>
    /// Per-layer input hidden 차원 (Gemma 4 전용). 0이면 미사용.
    /// </summary>
    [JsonPropertyName("hidden_size_per_layer_input")]
    public int HiddenSizePerLayerInput { get; init; }

    /// <summary>
    /// Per-layer input 임베딩 vocab 크기 (Gemma 4 전용).
    /// </summary>
    [JsonPropertyName("vocab_size_per_layer_input")]
    public int VocabSizePerLayerInput { get; init; }

    /// <summary>
    /// KV 공유 레이어 수. 마지막 N개 레이어가 이전 레이어의 KV를 재사용.
    /// </summary>
    [JsonPropertyName("num_kv_shared_layers")]
    public int NumKvSharedLayers { get; init; }

    /// <summary>
    /// 최종 logit softcapping 값 (tanh 기반). null이면 미적용.
    /// </summary>
    [JsonPropertyName("final_logit_softcapping")]
    public float? FinalLogitSoftcapping { get; init; }

    /// <summary>
    /// GPTQ 등 양자화 설정. null이면 비양자화 모델.
    /// </summary>
    [JsonPropertyName("quantization_config")]
    public QuantizationConfig? Quantization { get; set; }

    /// <summary>
    /// GPTQ 양자화 모델인지 여부.
    /// </summary>
    [JsonIgnore]
    public bool IsGptq => Quantization is { QuantMethod: "gptq" };

    // --- Vision / Multimodal fields (propagated from root config) ---

    /// <summary>
    /// Vision encoder configuration. Non-null when model is multimodal.
    /// </summary>
    [JsonIgnore]
    public VisionConfig? Vision { get; set; }

    /// <summary>
    /// Special token ID for image placeholder in input.
    /// </summary>
    [JsonIgnore]
    public int ImageTokenId { get; set; }

    /// <summary>
    /// Special token ID for beginning-of-image marker.
    /// </summary>
    [JsonIgnore]
    public int BoiTokenId { get; set; }

    /// <summary>
    /// Special token ID for end-of-image marker.
    /// </summary>
    [JsonIgnore]
    public int EoiTokenId { get; set; }

    /// <summary>
    /// Raw vision_config JSON element for deferred parsing.
    /// </summary>
    [JsonPropertyName("vision_config")]
    public JsonElement? VisionConfigRaw { get; init; }

    /// <summary>
    /// Root-level image_token_id.
    /// </summary>
    [JsonPropertyName("image_token_id")]
    public int? ImageTokenIdRaw { get; init; }

    /// <summary>
    /// Root-level boi_token_id.
    /// </summary>
    [JsonPropertyName("boi_token_id")]
    public int? BoiTokenIdRaw { get; init; }

    /// <summary>
    /// Root-level eoi_token_id.
    /// </summary>
    [JsonPropertyName("eoi_token_id")]
    public int? EoiTokenIdRaw { get; init; }

    /// <summary>
    /// config.json 파일을 로드하고 text_config가 있으면 내부 설정을 반환한다.
    /// quantization_config는 root에만 있으므로 TextConfig로 전파한다.
    /// vision_config와 special token IDs도 전파한다.
    /// </summary>
    public static ModelConfig Load(string path)
    {
        var json = File.ReadAllBytes(path);
        var config = JsonSerializer.Deserialize(json, ModelConfigJsonContext.Default.ModelConfig)
            ?? throw new InvalidOperationException("config.json 파싱 실패");

        // text_config가 있으면 그것을 사용 (멀티모달 모델 구조)
        if (config.TextConfig is { } textConfig)
        {
            // quantization_config is at root level, propagate to text_config
            textConfig.Quantization ??= config.Quantization;

            // Propagate vision config and special token IDs from root
            if (config.VisionConfigRaw is { } visionRaw)
            {
                textConfig.Vision = JsonSerializer.Deserialize(
                    visionRaw.GetRawText(), VisionConfigJsonContext.Default.VisionConfig);
            }
            textConfig.ImageTokenId = config.ImageTokenIdRaw ?? 258880;
            textConfig.BoiTokenId = config.BoiTokenIdRaw ?? 255999;
            textConfig.EoiTokenId = config.EoiTokenIdRaw ?? 258882;

            return textConfig;
        }
        return config;
    }
}

/// <summary>
/// Gemma 4 Vision Tower configuration (vision_config section of config.json).
/// </summary>
public sealed class VisionConfig
{
    [JsonPropertyName("hidden_size")]
    public int HiddenSize { get; init; }

    [JsonPropertyName("num_hidden_layers")]
    public int NumHiddenLayers { get; init; }

    [JsonPropertyName("num_attention_heads")]
    public int NumAttentionHeads { get; init; }

    [JsonPropertyName("num_key_value_heads")]
    public int NumKeyValueHeads { get; init; }

    [JsonPropertyName("head_dim")]
    public int HeadDim { get; init; }

    [JsonPropertyName("intermediate_size")]
    public int IntermediateSize { get; init; }

    [JsonPropertyName("patch_size")]
    public int PatchSize { get; init; }

    [JsonPropertyName("pooling_kernel_size")]
    public int PoolingKernelSize { get; init; }

    [JsonPropertyName("position_embedding_size")]
    public int PositionEmbeddingSize { get; init; }

    [JsonPropertyName("rms_norm_eps")]
    public float RmsNormEps { get; init; }

    [JsonPropertyName("hidden_activation")]
    public string HiddenActivation { get; init; } = "gelu_pytorch_tanh";

    [JsonPropertyName("standardize")]
    public bool Standardize { get; init; }

    [JsonPropertyName("use_clipped_linears")]
    public bool UseClippedLinears { get; init; }

    [JsonPropertyName("rope_parameters")]
    public JsonElement? RopeParametersRaw { get; init; }

    [JsonIgnore]
    public float RopeTheta
    {
        get
        {
            if (RopeParametersRaw is { } raw &&
                raw.TryGetProperty("rope_theta", out var theta))
                return theta.GetSingle();
            return 100.0f;
        }
    }

    /// <summary>
    /// Number of soft tokens per image after pooling.
    /// Default: total_patches / (pooling_kernel_size^2), capped at 280.
    /// </summary>
    [JsonPropertyName("default_output_length")]
    public int DefaultOutputLength { get; init; } = 280;

    [JsonIgnore]
    public int MaxSoftTokens => DefaultOutputLength;
}

[JsonSerializable(typeof(ModelConfig))]
[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
internal partial class ModelConfigJsonContext : JsonSerializerContext;

[JsonSerializable(typeof(VisionConfig))]
[JsonSourceGenerationOptions(PropertyNameCaseInsensitive = true)]
internal partial class VisionConfigJsonContext : JsonSerializerContext;

/// <summary>
/// GPTQ 양자화 설정.
/// </summary>
public sealed class QuantizationConfig
{
    [JsonPropertyName("quant_method")]
    public string QuantMethod { get; init; } = "";

    [JsonPropertyName("bits")]
    public int Bits { get; init; }

    [JsonPropertyName("group_size")]
    public int GroupSize { get; init; }

    [JsonPropertyName("desc_act")]
    public bool DescAct { get; init; }

    [JsonPropertyName("sym")]
    public bool Symmetric { get; init; }
}
