// QUASAR client replay on a headless Jetson (2026-12-12): mesh rebuild and draw time per server frame.
//
// Same content and method as the Quest 2 replay (experiment_summary/quest2_replay_20261204, Robot Lab server frames
// 626..691 exported from the evaluated Default QUASAR run, commit 1bca4f65): every server frame is loaded in order
// through QUASAR's own client path and rebuilt ONCE as streaming does (reference frame: all five layers; residual
// frame: residual update of the visible layer + the hidden and wide-FoV layers), QUASARReceiver::loadFrameFromFiles
// (added for this replay; loadFromFiles rebuilds every frame twice). Rebuild time = the receiver's own per-layer
// appendQuads + createMeshFromProxies GPU timestamps (QuadMesh, gputimer::measure), as on the desktop.
// Draw = qr_receiver's draw, unchanged (opaque, then transparent, then tonemap to screen) timed with
// gputimer::measure, from each client frame's exact local render pose (schedule of replay_600_663: client frames
// 600..663 and the server frame each shows). The draw is repeated --draw-reps times per client frame.
// Window: EGL device platform, pbuffer surface (no X server); same Config as qr_receiver (1920x1080, GL 4.6 core).
//
//   jetson_replay --data <quasar_frames dir> --schedule <poses.csv> --out <dir> [--first 626] [--last 691]
//                 [--draw-reps 10] [--fov 80] [--image-frame 651]
#include <Utils/GpuTimer.h>
#include <Utils/TimeUtils.h>
#include <Utils/FileIO.h>
#include <args/args.hxx>
#include <OpenGLApp.h>
#include <Renderers/ForwardRenderer.h>
#include <PostProcessing/Tonemapper.h>
#include <Receivers/QUASARReceiver.h>
#include <Quads/QuadMaterial.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

using namespace quasar;

class EGLHeadlessWindow : public Window {
public:
    explicit EGLHeadlessWindow(const Config& config) : width(config.width), height(config.height) {
        auto queryDevices = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
        auto getPlatformDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
        EGLDeviceEXT devices[8];
        EGLint numDevices = 0;
        if (!queryDevices || !getPlatformDisplay || !queryDevices(8, devices, &numDevices) || numDevices == 0)
            throw std::runtime_error("EGL: no devices");
        display = getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devices[0], nullptr);
        EGLint major, minor;
        if (!eglInitialize(display, &major, &minor)) throw std::runtime_error("EGL: initialize failed");
        const EGLint samples = config.pipeline.multiSampleState.numSamples;
        EGLint cfgAttr[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
                            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                            EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 8,
                            EGL_SAMPLE_BUFFERS, samples > 1 ? 1 : 0, EGL_SAMPLES, samples > 1 ? samples : 0, EGL_NONE};
        EGLConfig cfg;
        EGLint numCfg = 0;
        if (!eglChooseConfig(display, cfgAttr, &cfg, 1, &numCfg) || numCfg == 0) {
            spdlog::warn("EGL: no config with {} samples, using a single-sample surface", samples);
            cfgAttr[17] = 0; cfgAttr[19] = 0;
            if (!eglChooseConfig(display, cfgAttr, &cfg, 1, &numCfg) || numCfg == 0) throw std::runtime_error("EGL: config");
        }
        EGLint pbAttr[] = {EGL_WIDTH, (EGLint)width, EGL_HEIGHT, (EGLint)height,
                           EGL_GL_COLORSPACE, EGL_GL_COLORSPACE_SRGB, EGL_NONE};
        surface = eglCreatePbufferSurface(display, cfg, pbAttr);
        if (surface == EGL_NO_SURFACE) {
            spdlog::warn("EGL: no sRGB pbuffer, using a linear one");
            pbAttr[4] = EGL_NONE;
            surface = eglCreatePbufferSurface(display, cfg, pbAttr);
        }
        eglBindAPI(EGL_OPENGL_API);
        EGLint ctxAttr[] = {EGL_CONTEXT_MAJOR_VERSION, config.openglMajorVersion,
                            EGL_CONTEXT_MINOR_VERSION, config.openglMinorVersion,
                            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE};
        context = eglCreateContext(display, cfg, EGL_NO_CONTEXT, ctxAttr);
        if (context == EGL_NO_CONTEXT || !eglMakeCurrent(display, surface, surface, context))
            throw std::runtime_error("EGL: context");
        eglSwapInterval(display, config.enableVSync ? 1 : 0);
        if (!gladLoadGLLoader((GLADloadproc)eglGetProcAddress)) throw std::runtime_error("GLAD: load failed");
        spdlog::info("EGL {}.{}, GL {} | {}", major, minor, (const char*)glGetString(GL_VERSION),
                     (const char*)glGetString(GL_RENDERER));
    }
    ~EGLHeadlessWindow() override {
        eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(display, context);
        eglDestroySurface(display, surface);
        eglTerminate(display);
    }
    glm::uvec2 getSize() override { return {width, height}; }
    bool resized() override { return false; }
    Mouse getMouseButtons() override { return {}; }
    CursorPos getCursorPos() override { return {0.0, 0.0}; }
    Keys getKeys() override { return {}; }
    void setMouseCursor(bool) override {}
    ScrollOffset getScrollOffset() override { return {0.0, 0.0}; }
    double getTime() override {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void swapBuffers() override { eglSwapBuffers(display, surface); }
    bool tick() override { return true; }
    void close() override {}

private:
    uint width, height;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLSurface surface = EGL_NO_SURFACE;
    EGLContext context = EGL_NO_CONTEXT;
};

struct ClientFrame {
    int recordedFrameID;
    int serverFrame;
    glm::vec3 renderPos, recvPos;
    glm::quat renderRot, recvRot;
};

static std::vector<std::string> splitCSV(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(item);
    return out;
}

int main(int argc, char** argv) {
    args::ArgumentParser parser("QUASAR client replay, headless (Jetson)");
    args::ValueFlag<std::string> dataIn(parser, "data", "quasar_frames dir", {"data"}, args::Options::Required);
    args::ValueFlag<std::string> scheduleIn(parser, "schedule", "client frames + poses csv", {"schedule"}, args::Options::Required);
    args::ValueFlag<std::string> outIn(parser, "out", "output dir", {"out"}, args::Options::Required);
    args::ValueFlag<int> firstIn(parser, "first", "first server frame", {"first"}, 626);
    args::ValueFlag<int> lastIn(parser, "last", "last server frame", {"last"}, 691);
    args::ValueFlag<int> drawRepsIn(parser, "reps", "draws per client frame", {"draw-reps"}, 10);
    args::ValueFlag<float> fovIn(parser, "fov", "client FoV (deg)", {"fov"}, 80.0f);
    args::ValueFlag<std::string> imageFrameIn(parser, "image", "client frames to save as PNG (comma list)", {"image-frame"}, "651");
    args::ValueFlag<int> hiddenIn(parser, "layers", "max hidden layers", {"max-hidden-layers"}, 3);
    // Coverage check (2026-12-12, added after the timing runs; off by default): per client frame, render with
    // all layers (A), the visible layer only (B: layer 0 + residual mesh) and without the wide-FoV layer (C), each
    // with a sentinel background colour, and count the displayed pixels that change. A pixel that differs between A
    // and B is drawn by an auxiliary layer (it fills a hole of the visible layer or covers it). Two sentinels.
    args::Flag coverageIn(parser, "coverage", "count pixels drawn by the auxiliary layers", {"coverage"});
    try { parser.ParseCLI(argc, argv); }
    catch (const std::exception& e) { std::cerr << e.what() << "\n" << parser; return 1; }

    const Path dataPath(args::get(dataIn));
    std::set<int> imageFrames;
    for (const auto& v : splitCSV(args::get(imageFrameIn))) imageFrames.insert(std::stoi(v));
    const std::string outDir = args::get(outIn);
    const int maxLayers = args::get(hiddenIn) + 2;

    Config config{};
    config.title = "QUASAR Receiver";
    config.width = 1920;
    config.height = 1080;
    config.enableVSync = false;
    config.showWindow = false;
    const glm::uvec2 windowSize(config.width, config.height);
    auto window = std::make_shared<EGLHeadlessWindow>(config);
    config.window = window;

    ForwardRenderer renderer(config);
    Tonemapper tonemapper;
    Scene scene;
    PerspectiveCamera camera(windowSize);
    camera.setFovyDegrees(args::get(fovIn));

    QuadSet quadSet(windowSize);
    QUASARReceiver quasarReceiver(quadSet, maxLayers, "", "");

    // Scene exactly as qr_receiver (reverse layer order, wireframe nodes present but hidden).
    const std::vector<glm::vec4> colors = {glm::vec4(1, 1, 0, 1), glm::vec4(0, 0, 1, 1), glm::vec4(1, 0, 0, 1),
                                           glm::vec4(0, 1, 0, 1), glm::vec4(1, 0.5f, 0, 1)};
    std::vector<Node> refNodes(maxLayers), refNodeWireframes(maxLayers);
    for (int layer = maxLayers - 1; layer >= 0; layer--) {
        refNodes[layer].addEntity(&quasarReceiver.getMesh(layer));
        refNodes[layer].frustumCulled = false;
        scene.addChildNode(&refNodes[layer]);
        refNodeWireframes[layer].addEntity(&quasarReceiver.getMesh(layer));
        refNodeWireframes[layer].frustumCulled = false;
        refNodeWireframes[layer].wireframe = true;
        refNodeWireframes[layer].visible = false;
        refNodeWireframes[layer].overrideMaterial = new QuadMaterial({.baseColor = colors[layer % colors.size()]});
        scene.addChildNode(&refNodeWireframes[layer]);
    }
    Node resNode(&quasarReceiver.getResidualMesh());
    resNode.frustumCulled = false;
    scene.addChildNode(&resNode);
    QuadMaterial resNodeWireframeMaterial({.baseColor = glm::vec4(1.0f, 0.0f, 1.0f, 1.0f)});
    Node resNodeWireframe(&quasarReceiver.getResidualMesh());
    resNodeWireframe.frustumCulled = false;
    resNodeWireframe.wireframe = true;
    resNodeWireframe.visible = false;
    resNodeWireframe.overrideMaterial = &resNodeWireframeMaterial;
    scene.addChildNode(&resNodeWireframe);

    // Schedule: recorded_frame_id,server_frame,render tx..qw,recv tx..qw
    std::multimap<int, ClientFrame> byServer;
    {
        std::ifstream f(args::get(scheduleIn));
        std::string line;
        std::getline(f, line);
        while (std::getline(f, line)) {
            auto v = splitCSV(line);
            if (v.size() < 16) continue;
            ClientFrame c;
            c.recordedFrameID = std::stoi(v[0]);
            c.serverFrame = std::stoi(v[1]);
            c.renderPos = {std::stof(v[2]), std::stof(v[3]), std::stof(v[4])};
            c.renderRot = glm::quat(std::stof(v[8]), std::stof(v[5]), std::stof(v[6]), std::stof(v[7]));
            c.recvPos = {std::stof(v[9]), std::stof(v[10]), std::stof(v[11])};
            c.recvRot = glm::quat(std::stof(v[15]), std::stof(v[12]), std::stof(v[13]), std::stof(v[14]));
            byServer.emplace(c.serverFrame, c);
        }
    }

    std::ofstream build(outDir + "/build.csv"), draw(outDir + "/draw.csv"), check(outDir + "/pose_check.csv");
    build << "server_frame,frame_type,decompress_ms,mesh_gpu_ms";
    for (int l = 0; l < maxLayers; l++) build << ",layer_" << l << "_mesh_gpu_ms";
    build << ",transfer_ms,reconstruction_wall_ms,triangles\n";
    draw << "recorded_frame_id,server_frame,rep,draw_gpu_ms,triangles_drawn\n";
    check << "recorded_frame_id,server_frame,max_abs_view_diff_recv_pose_vs_camera_bin\n";
    std::ofstream coverage;
    if (args::get(coverageIn)) {
        coverage.open(outDir + "/coverage.csv");
        coverage << "recorded_frame_id,server_frame,sentinel,pixels,empty_scene_uniform,empty_all,empty_visible_only,"
                    "empty_no_wide,diff_all_vs_visible_only,diff_all_vs_no_wide,fill_all_vs_visible_only,"
                    "fill_all_vs_no_wide\n";
    }

    auto setPose = [](PerspectiveCamera& cam, const glm::vec3& p, const glm::quat& q) {
        cam.setPosition(p);
        cam.setRotationQuat(q);
        cam.updateViewMatrix();
    };

    for (int sf = args::get(firstIn); sf <= args::get(lastIn); sf++) {
        char name[32];
        std::snprintf(name, sizeof(name), "frame_%06d", sf);
        const Path d = dataPath / name;
        std::ifstream info((d / "frame_info.txt").str());
        std::string key;
        int value = -1, residual = -1;
        while (info >> key >> value) if (key == "residual_frame") residual = value;
        if (residual < 0) throw std::runtime_error("no frame_info for " + d.str());

        auto type = quasarReceiver.loadFrameFromFiles(d, residual == 1);
        const auto& st = quasarReceiver.stats;
        build << sf << "," << (type == QuadFrame::FrameType::REFERENCE ? "reference" : "residual") << ","
              << st.decompressTimeMs << "," << st.createMeshTimeMs;
        for (int l = 0; l < maxLayers; l++) build << "," << st.createMeshTimeMsByLayer[l];
        build << "," << st.transferTimeMs << "," << st.reconstructionWallTimeMs << "," << st.totalTriangles << "\n";

        auto range = byServer.equal_range(sf);
        for (auto it = range.first; it != range.second; ++it) {
            const ClientFrame& c = it->second;
            PerspectiveCamera recvCam(windowSize);
            recvCam.setFovyDegrees(args::get(fovIn));
            setPose(recvCam, c.recvPos, c.recvRot);
            const glm::mat4 a = recvCam.getViewMatrix(), b = quasarReceiver.getRemoteCamera().getViewMatrix();
            float maxDiff = 0.0f;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) maxDiff = std::max(maxDiff, std::abs(a[i][j] - b[i][j]));
            check << c.recordedFrameID << "," << sf << "," << maxDiff << "\n";

            setPose(camera, c.renderPos, c.renderRot);
            for (int rep = 0; rep < args::get(drawRepsIn); rep++) {
                RenderStats renderStats;
                const double ms = gputimer::measure([&]() {
                    quasarReceiver.setDrawState(QuadMesh::DrawState::OPAQUE);
                    renderStats = renderer.drawObjects(scene, camera);
                    quasarReceiver.setDrawState(QuadMesh::DrawState::TRANSPARENT);
                    renderStats += renderer.drawObjects(scene, camera, 0);
                    tonemapper.drawToScreen(renderer);
                });
                draw << c.recordedFrameID << "," << sf << "," << rep << "," << ms << "," << renderStats.trianglesDrawn << "\n";
                if (rep == 0 && imageFrames.count(c.recordedFrameID)) {
                    std::vector<unsigned char> px(windowSize.x * windowSize.y * 4), flipped(px.size());
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    glReadPixels(0, 0, windowSize.x, windowSize.y, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
                    for (uint y = 0; y < windowSize.y; y++)
                        std::copy_n(&px[(windowSize.y - 1 - y) * windowSize.x * 4], windowSize.x * 4, &flipped[y * windowSize.x * 4]);
                    FileIO::writeToPNG(outDir + "/client_frame_" + std::to_string(c.recordedFrameID) + ".png",
                                       windowSize.x, windowSize.y, 4, flipped.data());
                }
                window->swapBuffers();
            }

            if (args::get(coverageIn)) {
                const size_t n = static_cast<size_t>(windowSize.x) * windowSize.y;
                auto renderRead = [&](std::vector<uint32_t>& px) {
                    px.resize(n);
                    quasarReceiver.setDrawState(QuadMesh::DrawState::OPAQUE);
                    renderer.drawObjects(scene, camera);
                    quasarReceiver.setDrawState(QuadMesh::DrawState::TRANSPARENT);
                    renderer.drawObjects(scene, camera, 0);
                    tonemapper.drawToScreen(renderer);
                    glBindFramebuffer(GL_FRAMEBUFFER, 0);
                    glReadPixels(0, 0, windowSize.x, windowSize.y, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
                    for (auto& p : px) p &= 0x00FFFFFFu;   // RGB only
                };
                auto show = [&](bool visible, bool hidden, bool wide) {
                    refNodes[0].visible = visible;
                    resNode.visible = visible;
                    for (int l = 1; l < maxLayers - 1; l++) refNodes[l].visible = hidden;
                    refNodes[maxLayers - 1].visible = wide;
                };
                const glm::vec4 background = scene.backgroundColor;
                const glm::vec4 sentinels[2] = {glm::vec4(1.0f, 0.0f, 1.0f, 1.0f), glm::vec4(0.0f, 1.0f, 0.0f, 1.0f)};
                std::vector<uint32_t> E, A, B, C;
                for (int si = 0; si < 2; si++) {
                    scene.backgroundColor = sentinels[si];
                    show(false, false, false); renderRead(E);
                    const uint32_t s = E[n / 2];
                    const size_t eUniform = std::count(E.begin(), E.end(), s);
                    show(true, true, true);   renderRead(A);
                    show(true, false, false); renderRead(B);
                    show(true, true, false);  renderRead(C);
                    size_t emptyA = 0, emptyB = 0, emptyC = 0, diffAB = 0, diffAC = 0, fillAB = 0, fillAC = 0;
                    for (size_t i = 0; i < n; i++) {
                        emptyA += A[i] == s; emptyB += B[i] == s; emptyC += C[i] == s;
                        diffAB += A[i] != B[i]; diffAC += A[i] != C[i];
                        fillAB += (B[i] == s) && (A[i] != s); fillAC += (C[i] == s) && (A[i] != s);
                    }
                    if (si == 0 && imageFrames.count(c.recordedFrameID)) {
                        // all-layer image, darkened; red = drawn by the hidden layers, cyan = by the wide-FoV layer
                        std::vector<unsigned char> img(n * 4);
                        for (uint y = 0; y < windowSize.y; y++) for (uint x = 0; x < windowSize.x; x++) {
                            const size_t i = static_cast<size_t>(windowSize.y - 1 - y) * windowSize.x + x;
                            unsigned char* o = &img[(static_cast<size_t>(y) * windowSize.x + x) * 4];
                            const uint32_t p = A[i];
                            o[0] = (p & 0xFF) / 3; o[1] = ((p >> 8) & 0xFF) / 3; o[2] = ((p >> 16) & 0xFF) / 3; o[3] = 255;
                            if (A[i] != C[i]) { o[0] = 0; o[1] = 255; o[2] = 255; }
                            else if (A[i] != B[i]) { o[0] = 255; o[1] = 0; o[2] = 0; }
                        }
                        FileIO::writeToPNG(outDir + "/aux_pixels_" + std::to_string(c.recordedFrameID) + ".png",
                                           windowSize.x, windowSize.y, 4, img.data());
                    }
                    coverage << c.recordedFrameID << "," << sf << "," << si << "," << n << "," << eUniform << ","
                             << emptyA << "," << emptyB << "," << emptyC << "," << diffAB << "," << diffAC << ","
                             << fillAB << "," << fillAC << "\n";
                }
                scene.backgroundColor = background;
                show(true, true, true);
            }
        }
        spdlog::info("server frame {} ({}): mesh {:.2f} ms, decompress {:.2f} ms", sf,
                     residual ? "residual" : "reference", st.createMeshTimeMs, st.decompressTimeMs);
    }
    return 0;
}
