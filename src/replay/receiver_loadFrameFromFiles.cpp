
// Added for the Jetson replay (2026-12-12; additive, not used by any other app): load one exported server frame and
// rebuild it ONCE, as streaming does. loadFromFiles() rebuilds a frame twice (reference, then residual) and resets
// the per-layer stats vectors. Reference frame: visible + hidden + wide-FoV layers from quads<l>/depthOffsets<l>;
// residual frame: updated/revealed visible quads + hidden + wide-FoV layers (the visible reference mesh is kept from
// the previous reference frame, as in streaming).
QuadFrame::FrameType QUASARReceiver::loadFrameFromFiles(const Path& dataPath, bool residual) {
    stats.loadTimeMs = 0.0;
    stats.decompressTimeMs = 0.0;
    double startTime = timeutils::getTimeMicros();

    videoAtlasTexture.loadFromFile(dataPath / "color.jpg", true, true);
    alphaAtlasTexture.loadFromFile(dataPath / "alpha.png", true, false);

    const auto& metadata = FileIO::loadFromBinaryFile(dataPath / "metadata.bin");
    Params params;
    std::memcpy(&params, metadata.data(), metadata.size());
    if (params.numLayers != maxLayers) {
        throw std::runtime_error("loadFrameFromFiles: layer count does not match");
    }
    remoteCameraWideFOV.setFovyDegrees(params.wideFOV);
    setViewSphereDiameter(params.viewSphereDiameter);

    frameInUse->cameraPose.loadFromFile(dataPath / "camera.bin");
    frameInUse->cameraPose.copyPoseToCamera(remoteCamera);
    frameInUse->cameraPose.copyPoseToCamera(remoteCameraWideFOV, false);

    if (!residual) {
        for (int layer = 0; layer < maxLayers; layer++) {
            referenceFrames[layer].loadFromFiles(dataPath, layer);
        }
        stats.loadTimeMs += timeutils::microsToMillis(timeutils::getTimeMicros() - startTime);
        startTime = timeutils::getTimeMicros();
        frameInUse->frameType = QuadFrame::FrameType::REFERENCE;
        frameInUse->decompressReferenceHiddenLayersWideFOV(threadPool, referenceFrames);
    }
    else {
        for (int layer = 1; layer < maxLayers; layer++) {
            referenceFrames[layer].loadFromFiles(dataPath, layer);
        }
        residualFrame.loadFromFiles(dataPath);
        stats.loadTimeMs += timeutils::microsToMillis(timeutils::getTimeMicros() - startTime);
        startTime = timeutils::getTimeMicros();
        frameInUse->frameType = QuadFrame::FrameType::RESIDUAL;
        frameInUse->decompressResidualFrame(threadPool, residualFrame);
        frameInUse->decompressHiddenLayersWideFOV(threadPool, referenceFrames);
    }
    stats.decompressTimeMs = timeutils::microsToMillis(timeutils::getTimeMicros() - startTime);

    return reconstructFrame(frameInUse);
}
