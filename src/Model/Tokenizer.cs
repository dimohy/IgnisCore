using System.Text;
using System.Text.Json;

namespace IgnisCore.Model;

/// <summary>
/// BPE 토크나이저. tokenizer.json (HuggingFace) 및 tokenizer.model (SentencePiece) 형식을 지원한다.
/// </summary>
public sealed class Tokenizer
{
    private readonly string[] _vocab;
    private readonly Dictionary<string, int> _pieceToId;
    private readonly Dictionary<(string, string), int> _mergeRanks; // (left, right) → rank (낮을수록 우선)
    private readonly HashSet<int> _specialTokenIds;
    // Added tokens sorted by length descending for longest-match pre-split
    private readonly (string Text, int Id)[] _addedTokens;
    private readonly int _unkId;
    private readonly int _bosId;
    private readonly int _eosId;

    public int VocabSize => _vocab.Length;
    public int BosId => _bosId;
    public int EosId => _eosId;
    public int UnkId => _unkId;

    private Tokenizer(string[] vocab, Dictionary<(string, string), int> mergeRanks,
        HashSet<int> specialTokenIds, (string Text, int Id)[] addedTokens,
        int unkId, int bosId, int eosId)
    {
        _vocab = vocab;
        _mergeRanks = mergeRanks;
        _specialTokenIds = specialTokenIds;
        _addedTokens = addedTokens;
        _pieceToId = new Dictionary<string, int>(vocab.Length);

        for (int i = 0; i < vocab.Length; i++)
            _pieceToId[vocab[i]] = i;

        _unkId = unkId;
        _bosId = bosId;
        _eosId = eosId;
    }

    /// <summary>
    /// tokenizer.json (HuggingFace 형식) 또는 tokenizer.model (SentencePiece) 파일을 로드한다.
    /// </summary>
    public static Tokenizer Load(string path)
    {
        if (path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            return LoadTokenizerJson(path);
        return LoadSentencePiece(path);
    }

    /// <summary>
    /// 텍스트를 토큰 ID 시퀀스로 인코딩한다. BOS 토큰을 자동 추가한다.
    /// </summary>
    public int[] Encode(string text, bool addBos = true)
    {
        var tokens = new List<int>();
        if (addBos && _bosId >= 0)
            tokens.Add(_bosId);

        // Pre-split on added tokens (longest match first)
        var segments = SplitOnAddedTokens(text);
        foreach (var (segment, tokenId) in segments)
        {
            if (tokenId >= 0)
            {
                // Added token — emit directly
                tokens.Add(tokenId);
            }
            else
            {
                // Regular text — normalize (replace spaces with ▁) and BPE encode
                var normalized = segment.Replace(" ", "▁");
                var pieces = BpeEncode(normalized);
                foreach (var piece in pieces)
                    tokens.Add(_pieceToId.TryGetValue(piece, out var id) ? id : _unkId);
            }
        }

        return [.. tokens];
    }

    /// <summary>
    /// Split text into segments of (regular_text, -1) and (added_token, token_id).
    /// Added tokens are matched longest-first.
    /// </summary>
    private List<(string Text, int TokenId)> SplitOnAddedTokens(string text)
    {
        var result = new List<(string Text, int TokenId)>();
        int pos = 0;

        while (pos < text.Length)
        {
            int bestLen = 0;
            int bestId = -1;

            foreach (var (tokenText, tokenId) in _addedTokens)
            {
                if (pos + tokenText.Length <= text.Length &&
                    text.AsSpan(pos, tokenText.Length).SequenceEqual(tokenText))
                {
                    bestLen = tokenText.Length;
                    bestId = tokenId;
                    break; // Sorted by length desc, first match is longest
                }
            }

            if (bestLen > 0)
            {
                result.Add((text[pos..(pos + bestLen)], bestId));
                pos += bestLen;
            }
            else
            {
                // Accumulate regular text until next added token or end
                int start = pos;
                pos++;
                while (pos < text.Length)
                {
                    bool found = false;
                    foreach (var (tokenText, _) in _addedTokens)
                    {
                        if (pos + tokenText.Length <= text.Length &&
                            text.AsSpan(pos, tokenText.Length).SequenceEqual(tokenText))
                        {
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                    pos++;
                }
                result.Add((text[start..pos], -1));
            }
        }

        return result;
    }

    /// <summary>
    /// 토큰 ID 시퀀스를 텍스트로 디코딩한다.
    /// </summary>
    public string Decode(ReadOnlySpan<int> tokenIds) => Decode(tokenIds, skipSpecialTokens: true);

    /// <summary>
    /// Decode token IDs to text, optionally preserving special/control tokens.
    /// </summary>
    public string Decode(ReadOnlySpan<int> tokenIds, bool skipSpecialTokens)
    {
        var sb = new StringBuilder();
        var pendingBytes = new List<byte>();

        foreach (var id in tokenIds)
        {
            if (id < 0 || id >= _vocab.Length)
                continue;
            if (skipSpecialTokens && _specialTokenIds.Contains(id))
                continue;

            var piece = _vocab[id];

            // <0xHH> byte token — collect into buffer for proper UTF-8 decoding
            if (piece.Length is 6 && piece.StartsWith("<0x") && piece.EndsWith('>'))
            {
                var hex = piece.AsSpan(3, 2);
                if (byte.TryParse(hex, System.Globalization.NumberStyles.HexNumber, null, out var b))
                    pendingBytes.Add(b);
                continue;
            }

            // Flush pending bytes as UTF-8 before appending non-byte token
            if (pendingBytes.Count > 0)
            {
                sb.Append(Encoding.UTF8.GetString(pendingBytes.ToArray()));
                pendingBytes.Clear();
            }

            sb.Append(piece);
        }

        // Flush remaining bytes
        if (pendingBytes.Count > 0)
            sb.Append(Encoding.UTF8.GetString(pendingBytes.ToArray()));

        // ▁ → 공백 변환, 선행 공백 제거
        var result = sb.ToString().Replace('▁', ' ');
        return result.Length > 0 && result[0] is ' ' ? result[1..] : result;
    }

    public IncrementalDecoder CreateIncrementalDecoder(bool skipSpecialTokens = true)
        => new(this, skipSpecialTokens);

    public sealed class IncrementalDecoder
    {
        private readonly Tokenizer _tokenizer;
        private readonly bool _skipSpecialTokens;
        private readonly List<byte> _pendingBytes = [];
        private bool _hasEmittedText;

        internal IncrementalDecoder(Tokenizer tokenizer, bool skipSpecialTokens)
        {
            _tokenizer = tokenizer;
            _skipSpecialTokens = skipSpecialTokens;
        }

        public string Decode(int tokenId)
        {
            if (tokenId < 0 || tokenId >= _tokenizer._vocab.Length)
                return string.Empty;
            if (_skipSpecialTokens && _tokenizer._specialTokenIds.Contains(tokenId))
                return string.Empty;

            string piece = _tokenizer._vocab[tokenId];

            if (piece.Length is 6 && piece.StartsWith("<0x", StringComparison.Ordinal) && piece.EndsWith('>'))
            {
                var hex = piece.AsSpan(3, 2);
                if (byte.TryParse(hex, System.Globalization.NumberStyles.HexNumber, null, out var b))
                    _pendingBytes.Add(b);
                return string.Empty;
            }

            var sb = new StringBuilder(piece.Length + _pendingBytes.Count);
            if (_pendingBytes.Count > 0)
            {
                sb.Append(Encoding.UTF8.GetString(_pendingBytes.ToArray()));
                _pendingBytes.Clear();
            }

            sb.Append(piece);
            return NormalizeChunk(sb.ToString());
        }

        public string Flush()
        {
            if (_pendingBytes.Count is 0)
                return string.Empty;

            string value = Encoding.UTF8.GetString(_pendingBytes.ToArray());
            _pendingBytes.Clear();
            return NormalizeChunk(value);
        }

        private string NormalizeChunk(string value)
        {
            value = value.Replace('▁', ' ');
            if (!_hasEmittedText && value.Length > 0 && value[0] is ' ')
                value = value[1..];
            if (value.Length > 0)
                _hasEmittedText = true;
            return value;
        }
    }

    public string IdToToken(int id) =>
        id >= 0 && id < _vocab.Length ? _vocab[id] : "<unk>";

    private List<string> BpeEncode(string text)
    {
        // 초기: 각 문자를 개별 토큰으로 분리
        var symbols = new List<string>();
        foreach (var ch in text)
        {
            var s = ch.ToString();
            if (_pieceToId.ContainsKey(s))
            {
                symbols.Add(s);
            }
            else
            {
                // 바이트 폴백
                foreach (var b in Encoding.UTF8.GetBytes(s))
                    symbols.Add($"<0x{b:X2}>");
            }
        }

        // 반복적으로 가장 높은 우선순위(낮은 rank)의 인접 쌍을 병합
        while (symbols.Count >= 2)
        {
            int bestRank = int.MaxValue;
            int bestIdx = -1;

            for (int i = 0; i < symbols.Count - 1; i++)
            {
                if (_mergeRanks.TryGetValue((symbols[i], symbols[i + 1]), out var rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0)
                break;

            symbols[bestIdx] = symbols[bestIdx] + symbols[bestIdx + 1];
            symbols.RemoveAt(bestIdx + 1);
        }

        return symbols;
    }

    // ─── tokenizer.json (HuggingFace) 로더 ───

    private static Tokenizer LoadTokenizerJson(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement;
        var model = root.GetProperty("model");

        // Vocab: token → id
        var vocabObj = model.GetProperty("vocab");
        int maxId = 0;
        foreach (var kv in vocabObj.EnumerateObject())
        {
            int id = kv.Value.GetInt32();
            if (id > maxId) maxId = id;
        }

        var vocab = new string[maxId + 1];
        foreach (var kv in vocabObj.EnumerateObject())
            vocab[kv.Value.GetInt32()] = kv.Name;

        // null 슬롯 채우기
        for (int i = 0; i < vocab.Length; i++)
            vocab[i] ??= $"<unused_{i}>";

        // Merges: [left, right] 배열, 인덱스 = rank
        var mergesArray = model.GetProperty("merges");
        var mergeRanks = new Dictionary<(string, string), int>(mergesArray.GetArrayLength());
        int rank = 0;
        foreach (var merge in mergesArray.EnumerateArray())
        {
            string left, right;
            if (merge.ValueKind is JsonValueKind.Array)
            {
                left = merge[0].GetString()!;
                right = merge[1].GetString()!;
            }
            else
            {
                // "left right" 형식
                var parts = merge.GetString()!.Split(' ', 2);
                left = parts[0];
                right = parts[1];
            }
            mergeRanks.TryAdd((left, right), rank++);
        }

        // Special tokens and added tokens for pre-split
        var specialTokenIds = new HashSet<int>();
        var addedTokenList = new List<(string Text, int Id)>();
        int unkId = 3, bosId = 2, eosId = 1;

        if (root.TryGetProperty("added_tokens", out var addedTokens))
        {
            foreach (var token in addedTokens.EnumerateArray())
            {
                int id = token.GetProperty("id").GetInt32();
                string content = token.GetProperty("content").GetString()!;

                bool isSpecial = token.TryGetProperty("special", out var sp) && sp.GetBoolean();
                if (isSpecial)
                {
                    specialTokenIds.Add(id);

                    if (content is "<unk>") unkId = id;
                    else if (content is "<bos>") bosId = id;
                    else if (content is "<eos>") eosId = id;
                }

                // Collect all added tokens (special or not) for pre-split matching
                addedTokenList.Add((content, id));
            }
        }

        // Sort by length descending for longest-match-first
        var addedTokenArray = addedTokenList
            .OrderByDescending(t => t.Text.Length)
            .ToArray();

        return new Tokenizer(vocab, mergeRanks, specialTokenIds, addedTokenArray, unkId, bosId, eosId);
    }

    // ─── tokenizer.model (SentencePiece protobuf) 로더 ───

    private static Tokenizer LoadSentencePiece(string path)
    {
        var data = File.ReadAllBytes(path);
        var vocabList = new List<string>();
        var scoreList = new List<float>();

        int pos = 0;
        while (pos < data.Length)
        {
            var (fieldNumber, wireType) = ReadTag(data, ref pos);

            if (fieldNumber is 1 && wireType is 2)
            {
                int len = ReadVarint32(data, ref pos);
                int end = pos + len;
                string piece = "";
                float score = 0;

                while (pos < end)
                {
                    var (innerField, innerWire) = ReadTag(data, ref pos);
                    switch (innerField)
                    {
                        case 1 when innerWire is 2:
                            int strLen = ReadVarint32(data, ref pos);
                            piece = Encoding.UTF8.GetString(data, pos, strLen);
                            pos += strLen;
                            break;
                        case 2 when innerWire is 5:
                            score = BitConverter.ToSingle(data, pos);
                            pos += 4;
                            break;
                        default:
                            SkipField(data, ref pos, innerWire);
                            break;
                    }
                }

                vocabList.Add(piece);
                scoreList.Add(score);
            }
            else
            {
                SkipField(data, ref pos, wireType);
            }
        }

        var vocab = vocabList.ToArray();
        // SentencePiece: scores가 높을수록 우선. merge rank로 변환 (score 내림차순 → rank 오름차순)
        var mergeRanks = new Dictionary<(string, string), int>();
        // SentencePiece에서는 인접 토큰의 합이 vocab에 있으면 score를 rank처럼 사용
        // 단순화: 전체 vocab을 스캔하여 2-piece 합성 가능한 항목의 rank를 score 기반으로 설정
        var pieceToId = new Dictionary<string, int>(vocab.Length);
        for (int i = 0; i < vocab.Length; i++)
            pieceToId[vocab[i]] = i;

        // score가 높은 순서대로 rank 0, 1, 2... 할당
        var scored = new List<(int Id, string Piece, float Score)>();
        for (int i = 0; i < vocab.Length; i++)
            scored.Add((i, vocab[i], scoreList[i]));
        scored.Sort((a, b) => b.Score.CompareTo(a.Score));

        int rankCounter = 0;
        foreach (var (_, piece, _) in scored)
        {
            if (piece.Length < 2) continue;
            // 가능한 모든 2-분해에 대해 merge rank 설정
            for (int split = 1; split < piece.Length; split++)
            {
                var left = piece[..split];
                var right = piece[split..];
                if (pieceToId.ContainsKey(left) && pieceToId.ContainsKey(right))
                {
                    mergeRanks.TryAdd((left, right), rankCounter);
                    break; // 첫 번째 유효한 분해만 사용
                }
            }
            rankCounter++;
        }

        // 특수 토큰
        var specialTokenIds = new HashSet<int>();
        int unkId = pieceToId.GetValueOrDefault("<unk>", 0);
        int bosId = pieceToId.GetValueOrDefault("<s>", -1);
        int eosId = pieceToId.GetValueOrDefault("</s>", -1);
        if (bosId < 0) bosId = pieceToId.GetValueOrDefault("<bos>", -1);
        if (eosId < 0) eosId = pieceToId.GetValueOrDefault("<eos>", -1);

        foreach (var id in new[] { unkId, bosId, eosId })
        {
            if (id >= 0) specialTokenIds.Add(id);
        }

        return new Tokenizer(vocab, mergeRanks, specialTokenIds, [], unkId, bosId, eosId);
    }

    private static (int FieldNumber, int WireType) ReadTag(byte[] data, ref int pos)
    {
        int tag = ReadVarint32(data, ref pos);
        return (tag >> 3, tag & 0x7);
    }

    private static int ReadVarint32(byte[] data, ref int pos)
    {
        int result = 0, shift = 0;
        while (pos < data.Length)
        {
            byte b = data[pos++];
            result |= (b & 0x7F) << shift;
            if ((b & 0x80) is 0) return result;
            shift += 7;
        }
        return result;
    }

    private static void SkipField(byte[] data, ref int pos, int wireType)
    {
        switch (wireType)
        {
            case 0: while (pos < data.Length && (data[pos++] & 0x80) != 0) { } break;
            case 1: pos += 8; break;
            case 2: pos += ReadVarint32(data, ref pos); break;
            case 5: pos += 4; break;
        }
    }
}
