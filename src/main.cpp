#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <yaml-cpp/yaml.h>

namespace fs = std::filesystem;

struct Patch {
    cv::Mat image;
    cv::Rect roi;
};

struct Detection {
    cv::Rect2f box;
    float score = 0.0f;
    int cls = -1;
    cv::Mat mask;  // CV_8UC1, same size as source image (patch or full image)
};

struct Config {
    int input_w = 1280;
    int input_h = 1280;
    int num_classes = 80;
};

struct Args {
    std::string model;
    std::string img_dir;
    std::string save_dir;
    std::string yaml;
    int patch = 2160;
    int overlap = 200;
    int batch = 6;
    float score = 0.4f;
    float iou = 0.45f;
    std::string device = "cpu";  // cpu | gpu
    int warmup = 0;               // optional dry-run iterations before timed inference
    bool retina_masks = false;    // high-quality mask decode similar to YOLOv8 retina_masks
    float mask_thr = 0.5f;        // mask binarization threshold
    bool mask_refine = true;      // apply light smoothing to improve mask edges
};

static bool ParseBoolArg(const std::string& v) {
    std::string s = v;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return (s == "1" || s == "true" || s == "yes" || s == "on");
}

static Args ParseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto pos = s.find('=');
        if (pos == std::string::npos) continue;
        std::string k = s.substr(0, pos);
        std::string v = s.substr(pos + 1);
        if (k == "--model") a.model = v;
        else if (k == "--img_dir") a.img_dir = v;
        else if (k == "--save_dir") a.save_dir = v;
        else if (k == "--yaml") a.yaml = v;
        else if (k == "--patch") a.patch = std::stoi(v);
        else if (k == "--overlap") a.overlap = std::stoi(v);
        else if (k == "--batch") a.batch = std::stoi(v);
        else if (k == "--score") a.score = std::stof(v);
        else if (k == "--iou") a.iou = std::stof(v);
        else if (k == "--device") a.device = v;
        else if (k == "--warmup") a.warmup = std::stoi(v);
        else if (k == "--retina_masks") a.retina_masks = ParseBoolArg(v);
        else if (k == "--mask_thr") a.mask_thr = std::stof(v);
        else if (k == "--mask_refine") a.mask_refine = ParseBoolArg(v);
    }
    return a;
}

static Config LoadCfg(const std::string& yaml_path) {
    Config cfg;
    YAML::Node root = YAML::LoadFile(yaml_path);
    if (root["model"]) {
        auto m = root["model"];
        if (m["input_shape"] && m["input_shape"].IsSequence() && m["input_shape"].size() >= 4) {
            cfg.input_h = m["input_shape"][2].as<int>();
            cfg.input_w = m["input_shape"][3].as<int>();
        }
        if (m["num_classes"]) cfg.num_classes = m["num_classes"].as<int>();
    }
    return cfg;
}

static std::vector<Patch> CutImageWithSlidingWindow(const cv::Mat& src, int patch_size, int overlap) {
    std::vector<Patch> patches;
    if (src.empty()) return patches;
    int step = patch_size - overlap;
    for (int y = 0; y < src.rows; y += step) {
        for (int x = 0; x < src.cols; x += step) {
            int x1 = std::min(x + patch_size, src.cols);
            int y1 = std::min(y + patch_size, src.rows);
            int w = x1 - x;
            int h = y1 - y;
            if (w < patch_size / 2 || h < patch_size / 2) continue;
            cv::Rect roi(x, y, w, h);
            patches.push_back(Patch{src(roi).clone(), roi});
        }
    }
    return patches;
}

static float IoU(const cv::Rect2f& a, const cv::Rect2f& b) {
    float xx1 = std::max(a.x, b.x);
    float yy1 = std::max(a.y, b.y);
    float xx2 = std::min(a.x + a.width, b.x + b.width);
    float yy2 = std::min(a.y + a.height, b.y + b.height);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float uni = a.area() + b.area() - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

static std::vector<int> NMS(const std::vector<Detection>& dets, float iou_thr) {
    std::vector<int> idx(dets.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int i, int j) { return dets[i].score > dets[j].score; });
    std::vector<int> keep;
    std::vector<char> removed(dets.size(), 0);
    for (size_t m = 0; m < idx.size(); ++m) {
        int i = idx[m];
        if (removed[i]) continue;
        keep.push_back(i);
        for (size_t n = m + 1; n < idx.size(); ++n) {
            int j = idx[n];
            if (removed[j]) continue;
            if (dets[i].cls == dets[j].cls && IoU(dets[i].box, dets[j].box) > iou_thr) {
                removed[j] = 1;
            }
        }
    }
    return keep;
}

static cv::Mat DecodeSegMask(const std::vector<float>& coeffs,
                             const float* proto_ptr,
                             int mask_dim,
                             int proto_h,
                             int proto_w,
                             int dst_w,
                             int dst_h,
                             const cv::Rect2f& box,
                             bool retina_masks,
                             float mask_thr,
                             bool mask_refine) {
    cv::Mat logits(proto_h, proto_w, CV_32F, cv::Scalar(0.0f));
    const int plane_size = proto_h * proto_w;

    for (int k = 0; k < mask_dim; ++k) {
        const float* plane = proto_ptr + static_cast<size_t>(k) * plane_size;
        const float a = coeffs[static_cast<size_t>(k)];
        for (int i = 0; i < plane_size; ++i) {
            logits.ptr<float>()[i] += a * plane[i];
        }
    }

    float* p = logits.ptr<float>();
    for (int i = 0; i < plane_size; ++i) {
        p[i] = 1.0f / (1.0f + std::exp(-p[i]));
    }

    const int x1 = std::max(0, static_cast<int>(std::floor(box.x)));
    const int y1 = std::max(0, static_cast<int>(std::floor(box.y)));
    const int x2 = std::min(dst_w, static_cast<int>(std::ceil(box.x + box.width)));
    const int y2 = std::min(dst_h, static_cast<int>(std::ceil(box.y + box.height)));

    cv::Mat constrained = cv::Mat::zeros(dst_h, dst_w, CV_8U);

    if (retina_masks) {
        cv::Mat prob_resized;
        cv::resize(logits, prob_resized, cv::Size(dst_w, dst_h), 0, 0, cv::INTER_CUBIC);
        if (mask_refine) {
            cv::GaussianBlur(prob_resized, prob_resized, cv::Size(0, 0), 0.8);
        }
        cv::Mat mask_bin;
        cv::threshold(prob_resized, mask_bin, mask_thr, 255.0, cv::THRESH_BINARY);
        mask_bin.convertTo(mask_bin, CV_8U);
        if (mask_refine) {
            cv::morphologyEx(mask_bin, mask_bin, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
            cv::morphologyEx(mask_bin, mask_bin, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
        }
        if (x2 > x1 && y2 > y1) {
            cv::Rect r(x1, y1, x2 - x1, y2 - y1);
            mask_bin(r).copyTo(constrained(r));
        }
        return constrained;
    }

    // Fast path: crop in proto scale first, then resize only ROI area.
    const float sx = static_cast<float>(proto_w) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(proto_h) / static_cast<float>(dst_h);
    const int px1 = std::max(0, static_cast<int>(std::floor(x1 * sx)));
    const int py1 = std::max(0, static_cast<int>(std::floor(y1 * sy)));
    const int px2 = std::min(proto_w, static_cast<int>(std::ceil(x2 * sx)));
    const int py2 = std::min(proto_h, static_cast<int>(std::ceil(y2 * sy)));
    if (x2 > x1 && y2 > y1 && px2 > px1 && py2 > py1) {
        cv::Rect proto_roi(px1, py1, px2 - px1, py2 - py1);
        cv::Mat roi_prob = logits(proto_roi);
        cv::Mat roi_resized;
        cv::resize(roi_prob, roi_resized, cv::Size(x2 - x1, y2 - y1), 0, 0, cv::INTER_CUBIC);
        if (mask_refine) {
            cv::GaussianBlur(roi_resized, roi_resized, cv::Size(0, 0), 0.8);
        }
        cv::Mat roi_mask;
        cv::threshold(roi_resized, roi_mask, mask_thr, 255.0, cv::THRESH_BINARY);
        roi_mask.convertTo(roi_mask, CV_8U);
        if (mask_refine) {
            cv::morphologyEx(roi_mask, roi_mask, cv::MORPH_OPEN, cv::Mat::ones(3, 3, CV_8U));
            cv::morphologyEx(roi_mask, roi_mask, cv::MORPH_CLOSE, cv::Mat::ones(3, 3, CV_8U));
        }
        roi_mask.copyTo(constrained(cv::Rect(x1, y1, x2 - x1, y2 - y1)));
    }
    return constrained;
}

class ModelPredict {
public:
    explicit ModelPredict(const std::string& device = "cpu") : env_(ORT_LOGGING_LEVEL_WARNING, "yolox_cpp") {
        session_options_.SetIntraOpNumThreads(6);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        std::string dev = device;
        std::transform(dev.begin(), dev.end(), dev.begin(), ::tolower);
        want_cuda_ = (dev == "gpu" || dev == "cuda");

        if (want_cuda_) {
#ifdef USE_CUDA_EP
            try {
                OrtCUDAProviderOptions cuda_options{};
                cuda_options.device_id = 0;
                cuda_options.do_copy_in_default_stream = 1;
                Ort::ThrowOnError(Ort::GetApi().SessionOptionsAppendExecutionProvider_CUDA(session_options_, &cuda_options));
                cuda_enabled_ = true;
                std::cout << "[INFO] Execution Provider: CUDA\n";
            } catch (const std::exception& e) {
                std::cerr << "[WARN] Failed to enable CUDA EP, fallback to CPU: " << e.what() << "\n";
            }
#else
            std::cerr << "[WARN] This binary is built without CUDA EP support, fallback to CPU.\n";
#endif
        }

        if (!cuda_enabled_) {
            std::cout << "[INFO] Execution Provider: CPU\n";
        }
    }

    bool Load(const std::string& model_path, const Config& cfg) {
        cfg_ = cfg;
#ifdef _WIN32
        std::wstring wmodel(model_path.begin(), model_path.end());
        session_ = std::make_unique<Ort::Session>(env_, wmodel.c_str(), session_options_);
#else
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        input_name_ = session_->GetInputNameAllocated(0, allocator).get();
        output_names_.clear();
        const size_t output_count = session_->GetOutputCount();
        output_names_.reserve(output_count);
        for (size_t i = 0; i < output_count; ++i) {
            output_names_.push_back(session_->GetOutputNameAllocated(i, allocator).get());
        }
        if (output_names_.empty()) {
            throw std::runtime_error("Model has no outputs.");
        }
        return true;
    }

    std::vector<std::vector<Detection>> PredictBatch(const std::vector<cv::Mat>& imgs,
                                                     float score_thr,
                                                     float nms_iou,
                                                     bool retina_masks,
                                                     float mask_thr,
                                                     bool mask_refine) {
        std::vector<cv::Mat> resized;
        resized.reserve(imgs.size());
        for (const auto& m : imgs) {
            cv::Mat r;
            cv::resize(m, r, cv::Size(cfg_.input_w, cfg_.input_h));
            resized.push_back(r);
        }

        const int64_t b = static_cast<int64_t>(resized.size());
        std::vector<int64_t> shape = {b, 3, cfg_.input_h, cfg_.input_w};
        std::vector<float> input_tensor_data(static_cast<size_t>(b * 3 * cfg_.input_h * cfg_.input_w));

        size_t offset = 0;
        for (const auto& img : resized) {
            cv::Mat rgb;
            cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
            rgb.convertTo(rgb, CV_32F, 1.0 / 255.0);
            std::vector<cv::Mat> chs(3);
            cv::split(rgb, chs);
            for (int c = 0; c < 3; ++c) {
                size_t sz = static_cast<size_t>(cfg_.input_h * cfg_.input_w);
                std::memcpy(input_tensor_data.data() + offset, chs[c].ptr<float>(), sz * sizeof(float));
                offset += sz;
            }
        }

        auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, input_tensor_data.data(), input_tensor_data.size(), shape.data(), shape.size());

        const char* in_names[] = {input_name_.c_str()};
        std::vector<const char*> out_names;
        out_names.reserve(output_names_.size());
        for (const auto& n : output_names_) out_names.push_back(n.c_str());
        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     in_names,
                                     &input_tensor,
                                     1,
                                     out_names.data(),
                                     out_names.size());

        int det_idx = -1;
        int proto_idx = -1;
        std::vector<std::vector<int64_t>> out_shapes(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            out_shapes[i] = outputs[i].GetTensorTypeAndShapeInfo().GetShape();
            if (out_shapes[i].size() == 3 && out_shapes[i][0] == b) det_idx = static_cast<int>(i);
            if (out_shapes[i].size() == 4 && out_shapes[i][0] == b) proto_idx = static_cast<int>(i);
        }
        if (det_idx < 0 || proto_idx < 0) {
            throw std::runtime_error("Unsupported YOLOv8-seg output layout: expected 3D det + 4D proto.");
        }

        auto det_shape = out_shapes[static_cast<size_t>(det_idx)];
        auto proto_shape = out_shapes[static_cast<size_t>(proto_idx)];
        const float* det_ptr = outputs[static_cast<size_t>(det_idx)].GetTensorData<float>();
        const float* proto_ptr = outputs[static_cast<size_t>(proto_idx)].GetTensorData<float>();

        // det output could be [B, N, D] or [B, D, N], choose the plausible one.
        struct LayoutCandidate {
            bool valid = false;
            bool det_is_bnd = true;
            int64_t N = 0;
            int64_t D = 0;
            int cls_start = 4;
            bool with_obj = false;
            int cls_dim = 0;
            int score = -1;
        };

        const int mask_dim = static_cast<int>(proto_shape[1]);
        const int proto_h = static_cast<int>(proto_shape[2]);
        const int proto_w = static_cast<int>(proto_shape[3]);
        auto make_candidate = [&](bool bnd, int64_t n, int64_t d) -> LayoutCandidate {
            LayoutCandidate c;
            c.det_is_bnd = bnd;
            c.N = n;
            c.D = d;
            if (d < 6 || n <= 0) return c;

            auto try_mode = [&](int cls_start_try, bool with_obj_try) {
                int cls_dim_try = static_cast<int>(d) - cls_start_try - mask_dim;
                if (cls_dim_try <= 0) return;
                // Reasonable detector shapes: many anchors, limited class count.
                if (n < 32 || cls_dim_try > 1024) return;
                int sc = 0;
                if (cfg_.num_classes > 0 && cfg_.num_classes == cls_dim_try) sc += 1000;
                if (cls_dim_try <= 512) sc += 200;
                if (n >= 1000) sc += 100;
                if (cls_start_try == 4) sc += 10;  // prefer YOLOv8 style
                if (sc > c.score) {
                    c.valid = true;
                    c.cls_start = cls_start_try;
                    c.with_obj = with_obj_try;
                    c.cls_dim = cls_dim_try;
                    c.score = sc;
                }
            };

            try_mode(4, false);
            try_mode(5, true);
            return c;
        };

        LayoutCandidate cand_bnd = make_candidate(true, det_shape[1], det_shape[2]);
        LayoutCandidate cand_bdn = make_candidate(false, det_shape[2], det_shape[1]);

        LayoutCandidate picked;
        if (cand_bnd.valid && cand_bdn.valid) {
            picked = (cand_bnd.score >= cand_bdn.score) ? cand_bnd : cand_bdn;
        } else if (cand_bnd.valid) {
            picked = cand_bnd;
        } else if (cand_bdn.valid) {
            picked = cand_bdn;
        } else {
            throw std::runtime_error("Cannot infer det/class/mask dimensions from model outputs.");
        }

        bool det_is_bnd = picked.det_is_bnd;
        int64_t N = picked.N;
        int64_t D = picked.D;
        int cls_start = picked.cls_start;
        bool with_obj = picked.with_obj;
        int cls_dim = picked.cls_dim;

        if (cfg_.num_classes > 0 && cfg_.num_classes != cls_dim) {
            std::cerr << "[WARN] yaml num_classes=" << cfg_.num_classes
                      << " but model classes=" << cls_dim
                      << ", using model value.\n";
        }

        auto get_det = [&](int64_t bi, int64_t n, int64_t d) -> float {
            if (det_is_bnd) {
                return det_ptr[bi * N * D + n * D + d];
            }
            return det_ptr[bi * D * N + d * N + n];
        };

        std::vector<std::vector<Detection>> all_dets(static_cast<size_t>(b));
        for (int64_t bi = 0; bi < b; ++bi) {
            std::vector<Detection> dets;
            const float sx = static_cast<float>(imgs[bi].cols) / static_cast<float>(cfg_.input_w);
            const float sy = static_cast<float>(imgs[bi].rows) / static_cast<float>(cfg_.input_h);
            const float* proto_base = proto_ptr + static_cast<size_t>(bi) * mask_dim * proto_h * proto_w;
            for (int64_t n = 0; n < N; ++n) {
                const float cx = get_det(bi, n, 0);
                const float cy = get_det(bi, n, 1);
                const float w = get_det(bi, n, 2);
                const float h = get_det(bi, n, 3);

                int best_cls = 0;
                float best_sc = get_det(bi, n, cls_start);
                for (int c = 1; c < cls_dim; ++c) {
                    const float sc = get_det(bi, n, cls_start + c);
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_cls = c;
                    }
                }
                if (with_obj) best_sc *= get_det(bi, n, 4);
                if (best_sc < score_thr) continue;

                std::vector<float> coeffs(static_cast<size_t>(mask_dim), 0.0f);
                for (int k = 0; k < mask_dim; ++k) {
                    coeffs[static_cast<size_t>(k)] = get_det(bi, n, cls_start + cls_dim + k);
                }

                float x = (cx - w * 0.5f) * sx;
                float y = (cy - h * 0.5f) * sy;
                float rw = w * sx;
                float rh = h * sy;

                cv::Rect2f box(x, y, rw, rh);
                box.x = std::clamp(box.x, 0.0f, static_cast<float>(imgs[bi].cols - 1));
                box.y = std::clamp(box.y, 0.0f, static_cast<float>(imgs[bi].rows - 1));
                box.width = std::clamp(box.width, 0.0f, static_cast<float>(imgs[bi].cols) - box.x);
                box.height = std::clamp(box.height, 0.0f, static_cast<float>(imgs[bi].rows) - box.y);

                cv::Mat mask = DecodeSegMask(coeffs,
                                             proto_base,
                                             mask_dim,
                                             proto_h,
                                             proto_w,
                                             imgs[bi].cols,
                                             imgs[bi].rows,
                                             box,
                                             retina_masks,
                                             mask_thr,
                                             mask_refine);
                dets.push_back(Detection{box, best_sc, best_cls, mask});
            }

            auto keep = NMS(dets, nms_iou);
            std::vector<Detection> kept;
            kept.reserve(keep.size());
            for (int k : keep) kept.push_back(dets[k]);
            all_dets[bi] = std::move(kept);
        }
        return all_dets;
    }

private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Config cfg_;
    std::string input_name_;
    std::vector<std::string> output_names_;
    bool want_cuda_ = false;
    bool cuda_enabled_ = false;
};

int main(int argc, char** argv) {
    try {
        auto args = ParseArgs(argc, argv);
        if (args.model.empty() || args.img_dir.empty() || args.save_dir.empty() || args.yaml.empty()) {
            std::cerr << "Usage: yolox_cpp --model=... --img_dir=... --save_dir=... --yaml=... [--device=cpu|gpu] [--warmup=N] [--retina_masks=0|1] [--mask_thr=0.5] [--mask_refine=0|1]\n";
            return 1;
        }
        {
            std::string dev = args.device;
            std::transform(dev.begin(), dev.end(), dev.begin(), ::tolower);
            if (dev != "cpu" && dev != "gpu" && dev != "cuda") {
                std::cerr << "[ERROR] --device must be cpu or gpu\n";
                return 1;
            }
        }
        if (args.warmup < 0) {
            std::cerr << "[ERROR] --warmup must be >= 0\n";
            return 1;
        }
        if (args.mask_thr <= 0.0f || args.mask_thr >= 1.0f) {
            std::cerr << "[ERROR] --mask_thr must be in (0, 1)\n";
            return 1;
        }

        fs::create_directories(args.save_dir);
        Config cfg = LoadCfg(args.yaml);
        ModelPredict predictor(args.device);
        predictor.Load(args.model, cfg);

        std::vector<fs::path> images;
        for (const auto& e : fs::directory_iterator(args.img_dir)) {
            if (!e.is_regular_file()) continue;
            auto ext = e.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") images.push_back(e.path());
        }
        std::sort(images.begin(), images.end());

        using Clock = std::chrono::steady_clock;
        if (args.warmup > 0) {
            const int wb = std::max(1, args.batch);
            std::vector<cv::Mat> dummy;
            dummy.reserve(static_cast<size_t>(wb));
            cv::Mat blank(cfg.input_h, cfg.input_w, CV_8UC3, cv::Scalar(0, 0, 0));
            for (int i = 0; i < wb; ++i) dummy.push_back(blank.clone());
            auto t0 = Clock::now();
            for (int w = 0; w < args.warmup; ++w) {
                (void)predictor.PredictBatch(dummy, args.score, args.iou, args.retina_masks, args.mask_thr, args.mask_refine);
            }
            auto t1 = Clock::now();
            const double wms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[INFO] warmup: iterations=" << args.warmup << ", batch=" << wb
                      << ", total_ms=" << wms << ", avg_ms_per_iter=" << (wms / static_cast<double>(args.warmup))
                      << " (not included in timing summary)\n";
        }

        double total_infer_ms = 0.0;
        double total_pipeline_ms = 0.0;
        size_t total_batches = 0;
        size_t total_patches = 0;
        size_t processed_images = 0;
        auto all_begin = Clock::now();

        for (const auto& p : images) {
            auto img_begin = Clock::now();
            cv::Mat img = cv::imread(p.string());
            if (img.empty()) continue;

            auto patches = CutImageWithSlidingWindow(img, args.patch, args.overlap);
            total_patches += patches.size();
            std::vector<Detection> global_dets;
            double image_infer_ms = 0.0;

            for (size_t i = 0; i < patches.size(); i += static_cast<size_t>(args.batch)) {
                size_t end = std::min(i + static_cast<size_t>(args.batch), patches.size());
                std::vector<cv::Mat> batch_imgs;
                batch_imgs.reserve(end - i);
                for (size_t j = i; j < end; ++j) batch_imgs.push_back(patches[j].image);

                auto infer_begin = Clock::now();
                auto outputs = predictor.PredictBatch(batch_imgs, args.score, args.iou, args.retina_masks, args.mask_thr, args.mask_refine);
                auto infer_end = Clock::now();
                const double infer_ms = std::chrono::duration<double, std::milli>(infer_end - infer_begin).count();
                image_infer_ms += infer_ms;
                total_infer_ms += infer_ms;
                ++total_batches;

                for (size_t j = 0; j < outputs.size(); ++j) {
                    const auto& roi = patches[i + j].roi;
                    for (auto d : outputs[j]) {
                        cv::Mat full_mask = cv::Mat::zeros(img.rows, img.cols, CV_8U);
                        d.mask.copyTo(full_mask(roi));
                        d.mask = full_mask;
                        d.box.x += static_cast<float>(roi.x);
                        d.box.y += static_cast<float>(roi.y);
                        global_dets.push_back(d);
                    }
                }
            }

            auto keep = NMS(global_dets, args.iou);
            for (int k : keep) {
                const auto& d = global_dets[k];
                cv::Scalar color(30 + (d.cls * 53) % 200, 80 + (d.cls * 97) % 150, 180 + (d.cls * 29) % 70);
                cv::Mat overlay(img.size(), img.type(), color);
                overlay.copyTo(img, d.mask);
                cv::rectangle(img, d.box, cv::Scalar(0, 255, 0), 2);
                cv::putText(img, std::to_string(d.cls) + ":" + cv::format("%.2f", d.score),
                            cv::Point(static_cast<int>(d.box.x), std::max(0, static_cast<int>(d.box.y) - 5)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
            }

            fs::path out = fs::path(args.save_dir) / p.filename();
            cv::imwrite(out.string(), img);
            auto img_end = Clock::now();
            const double image_total_ms = std::chrono::duration<double, std::milli>(img_end - img_begin).count();
            total_pipeline_ms += image_total_ms;
            ++processed_images;
            std::cout << "[INFO] done: " << p.filename().string()
                      << ", patches=" << patches.size()
                      << ", dets=" << keep.size()
                      << ", infer_ms=" << image_infer_ms
                      << ", total_ms=" << image_total_ms << "\n";
        }

        auto all_end = Clock::now();
        const double all_ms = std::chrono::duration<double, std::milli>(all_end - all_begin).count();
        if (processed_images > 0) {
            std::cout << "[INFO] timing summary: images=" << processed_images
                      << ", total_ms=" << all_ms
                      << ", avg_total_ms_per_image=" << (total_pipeline_ms / static_cast<double>(processed_images))
                      << ", avg_infer_ms_per_image=" << (total_infer_ms / static_cast<double>(processed_images))
                      << ", avg_infer_ms_per_batch=" << (total_batches > 0 ? total_infer_ms / static_cast<double>(total_batches) : 0.0)
                      << ", total_patches=" << total_patches
                      << ", total_batches=" << total_batches << "\n";
        }
        std::cout << "[INFO] all done\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << "\n";
        return 2;
    }
}
