EVAL_SAMPLES = [
    {
        "id": "vi_systems",
        "lang": "Tiếng Việt (Kỹ thuật Hệ thống)",
        "text": (
            "Trong kiến trúc máy tính hiện đại, nút thắt cổ chai lớn nhất khi chạy mô hình "
            "ngôn ngữ lớn không nằm ở tốc độ tính toán của bộ xử lý mà nằm ở băng thông bộ nhớ. "
            "Mỗi khi sinh ra một token mới trong pha giải mã, hệ thống buộc phải đọc toàn bộ "
            "trọng số của mô hình từ RAM hoặc VRAM lên các thanh ghi tính toán. Nếu dữ liệu "
            "nằm gọn trong bộ nhớ đệm L1 hoặc L2, tốc độ truy xuất có thể cao gấp hàng chục lần "
            "so với bộ nhớ chính DDR4. Vì vậy, lượng tử hóa trọng số xuống 1.58-bit và thay thế "
            "KV-Cache tuyến tính bằng bộ nhớ trạng thái cố định là hai đòn bẩy quan trọng nhất "
            "để chạy trí tuệ nhân tạo mượt mà trên phần cứng cá nhân không có card đồ họa mạnh."
        ),
    },
    {
        "id": "vi_software",
        "lang": "Tiếng Việt (Kỹ thuật Phần mềm)",
        "text": (
            "Khi thiết kế một dịch vụ backend chịu tải cao, lập trình viên cần phân biệt rõ "
            "giữa độ trễ trung bình và độ trễ đuôi ở phân vị P99. Một truy vấn cơ sở dữ liệu "
            "chậm do thiếu chỉ mục hoặc khóa bảng quá lâu có thể làm tắc nghẽn toàn bộ hàng đợi "
            "kết nối. Để xử lý triệt để, hệ thống thường áp dụng cơ chế bất đồng bộ, bộ nhớ đệm "
            "nhiều tầng, giới hạn tốc độ yêu cầu và ghi nhận dấu vết phân tán nhằm định vị chính "
            "xác khâu gây nghẽn trước khi tiến hành tối ưu mã nguồn."
        ),
    },
    {
        "id": "code_python",
        "lang": "Mã nguồn Python (Thuật toán)",
        "text": (
            "def binary_search_left(arr: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(arr)\n"
            "    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid\n"
            "    return lo\n\n"
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    intervals.sort(key=lambda x: x[0])\n"
            "    merged = [intervals[0]]\n"
            "    for start, end in intervals[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
    },
    {
        "id": "code_cpp_simd",
        "lang": "Mã nguồn C++ (Bộ nhớ & Con trỏ)",
        "text": (
            "#include <cstdint>\n"
            "#include <cmath>\n\n"
            "float dot_product(const float* a, const float* b, int n) {\n"
            "    float sum = 0.0f;\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        sum += a[i] * b[i];\n"
            "    }\n"
            "    return sum;\n"
            "}\n\n"
            "void l2_normalize(float* x, int n) {\n"
            "    float norm_sq = dot_product(x, x, n);\n"
            "    float inv_norm = 1.0f / std::sqrt(norm_sq + 1e-12f);\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        x[i] *= inv_norm;\n"
            "    }\n"
            "}\n"
        ),
    },
]

GEN_PROMPTS = [
    {
        "id": "gen_vi_short",
        "label": "Tiếng Việt ngắn (~45 token)",
        "prompt": (
            "Giải thích ngắn gọn sự khác nhau giữa bộ nhớ Stack và bộ nhớ Heap trong lập trình hệ thống:\n"
            "1. Bộ nhớ Stack:"
        ),
        "max_new_tokens": 48,
    },
    {
        "id": "gen_py_code",
        "label": "Sinh code Python thật (~35 token)",
        "prompt": (
            "def lru_cache_get_set_demo():\n"
            "    \"\"\"Cài đặt bộ nhớ đệm LRU đơn giản bằng OrderedDict trong Python.\"\"\"\n"
            "    from collections import OrderedDict\n"
            "    class LRUCache:\n"
        ),
        "max_new_tokens": 48,
    },
]
