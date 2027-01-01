import XCTest
@testable import MalmApp

final class ServerModelsAndLifecycleTests: XCTestCase {
    private func makeIsolatedDefaults() -> (UserDefaults, String) {
        let suite = "malm.lifecycle.test.\(UUID().uuidString)"
        let ud = UserDefaults(suiteName: suite)!
        return (ud, suite)
    }

    private func makeTempChatsURL() throws -> (URL, URL) {
        let dir = FileManager.default.temporaryDirectory
            .appending(path: "malm-store-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return (dir, dir.appending(path: "chats.json"))
    }

    // MARK: - Server Response Decoding

    func testResidencyResponseDecodingFullAndPartial() throws {
        let fullJSON = """
        {
          "resident": false,
          "idle_unpin_sec": 300,
          "allocated_mib": 0
        }
        """
        let full = try JSONDecoder().decode(ResidencyResponse.self, from: Data(fullJSON.utf8))
        XCTAssertEqual(full.resident, false)
        XCTAssertEqual(full.idleUnpinSec, 300)
        XCTAssertEqual(full.allocatedMib, 0)

        let partial = try JSONDecoder().decode(ResidencyResponse.self, from: Data("{\"resident\": true}".utf8))
        XCTAssertEqual(partial.resident, true)
        XCTAssertNil(partial.idleUnpinSec)
        XCTAssertNil(partial.allocatedMib)
    }

    func testEngineConfigResponseDecodingFullAliasAndPartial() throws {
        let fullJSON = """
        {
          "reasoning_effort_default": "high",
          "ctx_limit": 32768,
          "idle_unpin_sec": 60
        }
        """
        let full = try JSONDecoder().decode(EngineConfigResponse.self, from: Data(fullJSON.utf8))
        XCTAssertEqual(full.reasoningEffortDefault, "high")
        XCTAssertEqual(full.ctxLimit, 32768)
        XCTAssertEqual(full.idleUnpinSec, 60)

        let aliasJSON = """
        {
          "reasoning_effort_default": "xhigh",
          "max_ctx": 16384
        }
        """
        let alias = try JSONDecoder().decode(EngineConfigResponse.self, from: Data(aliasJSON.utf8))
        XCTAssertEqual(alias.reasoningEffortDefault, "xhigh")
        XCTAssertEqual(alias.ctxLimit, 16384)
        XCTAssertNil(alias.idleUnpinSec)

        let empty = try JSONDecoder().decode(EngineConfigResponse.self, from: Data("{}".utf8))
        XCTAssertNil(empty.reasoningEffortDefault)
        XCTAssertNil(empty.ctxLimit)
        XCTAssertNil(empty.idleUnpinSec)
    }

    func testEngineStatsDecodingModernAndLegacyPayloads() throws {
        let modernJSON = """
        {
          "status": "ready",
          "engine": "malm",
          "version": "0.9.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "allocated_mib": 21094,
          "resident": true,
          "idle_unpin_sec": 60,
          "max_ctx": 32768,
          "decode_tok_s": 175.4,
          "prefill_tok_s": 420.1,
          "ttft_ms": 310.0,
          "engram_hit_rate": 0.12,
          "mtp_accept_rate": 0.74,
          "total_requests": 5,
          "total_tokens": 1200,
          "vision_ready": true,
          "drafter": "dflash2+hybrid",
          "kv_quant": "q8_0",
          "reasoning_effort_default": "low",
          "queued_requests": 1,
          "active_slots": 2,
          "aggregate_decode_tok_s": 241.4,
          "active_request": {
            "active": true,
            "stage": "decoding",
            "prompt_tokens": 256,
            "cached_tokens": 128,
            "cache_source": "ram",
            "output_tokens": 42,
            "live_decode_tok_s": 180.0,
            "elapsed_ms": 620.0,
            "drafter": "dflash2+hybrid"
          }
        }
        """
        let modern = try JSONDecoder().decode(EngineStats.self, from: Data(modernJSON.utf8))
        XCTAssertEqual(modern.maxCtx, 32768)
        XCTAssertEqual(modern.ctxLimit, 32768)
        XCTAssertEqual(modern.reasoningEffortDefault, "low")
        XCTAssertTrue(modern.visionReady)
        XCTAssertEqual(modern.activeRequest?.stage, "decoding")
        XCTAssertEqual(modern.queuedRequests, 1)
        XCTAssertEqual(modern.activeSlots, 2)
        XCTAssertEqual(modern.aggregateDecodeTokS ?? 0, 241.4, accuracy: 0.01)

        // Supports ctx_limit alias if server returns ctx_limit instead of max_ctx
        let ctxLimitAliasJSON = """
        {
          "status": "ready",
          "engine": "malm",
          "version": "0.9.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "ctx_limit": 16384,
          "decode_tok_s": 0.0,
          "prefill_tok_s": 0.0,
          "ttft_ms": 0.0,
          "engram_hit_rate": 0.0,
          "mtp_accept_rate": 0.0,
          "total_requests": 0,
          "total_tokens": 0
        }
        """
        let aliased = try JSONDecoder().decode(EngineStats.self, from: Data(ctxLimitAliasJSON.utf8))
        XCTAssertEqual(aliased.ctxLimit, 16384)
        XCTAssertEqual(aliased.maxCtx, 16384)

        // Older server payload missing all optional newer fields
        let legacyJSON = """
        {
          "status": "ready",
          "engine": "malm",
          "version": "0.1.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "decode_tok_s": 95.0,
          "prefill_tok_s": 280.0,
          "ttft_ms": 500.0,
          "engram_hit_rate": 0.0,
          "mtp_accept_rate": 0.5,
          "total_requests": 1,
          "total_tokens": 100
        }
        """
        let legacy = try JSONDecoder().decode(EngineStats.self, from: Data(legacyJSON.utf8))
        XCTAssertFalse(legacy.visionReady)
        XCTAssertEqual(legacy.reasoningEffortDefault, "off")
        XCTAssertNil(legacy.maxCtx)
        XCTAssertNil(legacy.ctxLimit)
        XCTAssertNil(legacy.resident)
        XCTAssertNil(legacy.idleUnpinSec)
        XCTAssertNil(legacy.recentRequests)
        XCTAssertNil(legacy.activeSlots)
        XCTAssertNil(legacy.aggregateDecodeTokS)
        XCTAssertNil(legacy.activeRequest)
    }

    @MainActor
    func testMultiSlotLiveActivityFormatting() throws {
        let (ud, suite) = makeIsolatedDefaults()
        defer { ud.removePersistentDomain(forName: suite) }
        let (dir, chatsURL) = try makeTempChatsURL()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = MalmStore(userDefaults: ud, chatsFileURL: chatsURL, startBackgroundTasks: false)
        store.engineMode = .answering

        let json = """
        {
          "status": "generating",
          "engine": "malm",
          "version": "0.6.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 21845,
          "max_buffer_mib": 16384,
          "allocated_mib": 20597,
          "resident": true,
          "decode_tok_s": 119.5,
          "prefill_tok_s": 1100.0,
          "ttft_ms": 150.0,
          "engram_hit_rate": 0.5,
          "mtp_accept_rate": 0.8,
          "total_requests": 4,
          "total_tokens": 512,
          "queued_requests": 1,
          "active_slots": 4,
          "aggregate_decode_tok_s": 228.4,
          "active_request": {
            "active": true,
            "stage": "decoding",
            "prompt_tokens": 120,
            "output_tokens": 40,
            "live_decode_tok_s": 62.0,
            "elapsed_ms": 800.0,
            "drafter": "mtp"
          }
        }
        """
        store.stats = try JSONDecoder().decode(EngineStats.self, from: Data(json.utf8))
        XCTAssertTrue(store.isBusy)
        XCTAssertEqual(store.activeSlotsCount, 4)
        XCTAssertEqual(store.liveActivityText, "4 slots · 228 tok/s · 1 queued")
        XCTAssertEqual(store.liveActivityCompactText, "4× · 228 tok/s · +1")

        // When aggregate_decode_tok_s is 0 (all slots prefilling), still shows multi-slot count cleanly
        store.stats?.aggregateDecodeTokS = 0
        store.stats?.queuedRequests = 0
        XCTAssertEqual(store.liveActivityText, "4 active slots")
        XCTAssertEqual(store.liveActivityCompactText, "4 slots")
    }

    // MARK: - Daemon Launch Arguments & Environment

    func testDaemonLaunchConfigurationArgumentsAndEnvironment() {
        let spec = MalmStore.daemonLaunchConfiguration(
            configuredCtx: 16384,
            serverDefaultReasoningEffort: .high,
            idleUnpinSec: 300
        )
        XCTAssertEqual(spec.arguments, ["serve", "--port", "7420", "--ctx", "16384"])
        XCTAssertEqual(
            spec.envOverrides,
            [
                "MALM_IDLE_UNPIN_SEC": "300",
                "MALM_REASONING_EFFORT": "high",
            ]
        )

        // Merges into base environment without clobbering explicit user env vars
        let merged = spec.mergedEnvironment(with: [
            "PATH": "/usr/bin",
            "MALM_REASONING_EFFORT": "xhigh",
        ])
        XCTAssertEqual(merged["PATH"], "/usr/bin")
        XCTAssertEqual(merged["MALM_IDLE_UNPIN_SEC"], "300")
        XCTAssertEqual(merged["MALM_REASONING_EFFORT"], "xhigh")

        // Clamps out-of-bounds context & idle values safely
        let clampedLow = MalmStore.daemonLaunchConfiguration(
            configuredCtx: 256,
            serverDefaultReasoningEffort: .off,
            idleUnpinSec: -10
        )
        XCTAssertEqual(clampedLow.arguments, ["serve", "--port", "7420", "--ctx", "2048"])
        XCTAssertEqual(clampedLow.envOverrides["MALM_IDLE_UNPIN_SEC"], "0")
        XCTAssertEqual(clampedLow.envOverrides["MALM_REASONING_EFFORT"], "off")

        let clampedZeroAndHigh = MalmStore.daemonLaunchConfiguration(
            configuredCtx: 0,
            serverDefaultReasoningEffort: .xhigh,
            idleUnpinSec: 999_999
        )
        XCTAssertEqual(clampedZeroAndHigh.arguments, ["serve", "--port", "7420", "--ctx", "65536"])
        XCTAssertEqual(clampedZeroAndHigh.envOverrides["MALM_IDLE_UNPIN_SEC"], "86400")
        XCTAssertEqual(clampedZeroAndHigh.envOverrides["MALM_REASONING_EFFORT"], "xhigh")

        let hereticSpec = MalmStore.daemonLaunchConfiguration(
            configuredCtx: 65536,
            serverDefaultReasoningEffort: .off,
            idleUnpinSec: 60,
            modelVariant: .hereticV3
        )
        XCTAssertEqual(hereticSpec.envOverrides["MALM_VARIANT"], "heretic-v3")
        XCTAssertEqual(ModelVariant.fromServerModelID("qwen4-35b-a3b"), .stock)
        XCTAssertEqual(ModelVariant.fromServerModelID("qwen4-35b-a3b-heretic-v3"), .hereticV3)
        XCTAssertTrue(
            MalmStore.needsRestartForModelVariant(
                isConnected: true,
                isManagingDaemon: true,
                activeServerModelID: "qwen4-35b-a3b",
                configuredModelVariant: .hereticV3
            )
        )
        XCTAssertFalse(
            MalmStore.needsRestartForModelVariant(
                isConnected: true,
                isManagingDaemon: true,
                activeServerModelID: "qwen4-35b-a3b-heretic-v3",
                configuredModelVariant: .hereticV3
            )
        )

        XCTAssertEqual(MalmStore.modelVariantDownloadLabel(stockInstalled: true), "Download (~210 MB)")
        XCTAssertEqual(MalmStore.modelVariantDownloadLabel(stockInstalled: false), "Download (20.5 GB)")

        let cloneLine = MalmStore.parseFetchProgressLine(
            "malm fetch: using APFS CoW delta-fetch from stock Shard 1 (~210.4 MiB vs 20.5 GB)..."
        )
        XCTAssertEqual(cloneLine?.fraction, 0.05)
        XCTAssertEqual(cloneLine?.status, "Cloning Stock Shard 1 (~0 MB)…")

        let patchLine = MalmStore.parseFetchProgressLine("malm fetch: patched 105.2 / 210.4 MiB")
        XCTAssertNotNil(patchLine)
        XCTAssertEqual(patchLine?.fraction ?? 0, 0.44, accuracy: 0.01)
        XCTAssertEqual(patchLine?.status, "Downloading delta (105 / 210 MB)…")

        let verifyLine = MalmStore.parseFetchProgressLine("malm fetch: verifying full 20.52 GB SHA-256 against HF LFS digest...")
        XCTAssertEqual(verifyLine?.fraction, 0.85)
        XCTAssertEqual(verifyLine?.status, "Verifying full SHA-256…")

        let doneLine = MalmStore.parseFetchProgressLine("malm fetch: verified SHA-256 (40c7...) -> /tmp/x")
        XCTAssertEqual(doneLine?.fraction, 1.0)
        XCTAssertEqual(doneLine?.status, "Verified SHA-256")
        XCTAssertNil(MalmStore.parseFetchProgressLine("   "))
    }

    // MARK: - Daemon Lifecycle & State Helpers

    func testEngineStatusModeProperties() {
        XCTAssertTrue(EngineStatusMode.ready.isUp)
        XCTAssertFalse(EngineStatusMode.ready.isLoading)
        XCTAssertEqual(EngineStatusMode.ready.dotKind, .ready)

        XCTAssertTrue(EngineStatusMode.answering.isUp)
        XCTAssertFalse(EngineStatusMode.answering.isLoading)
        XCTAssertEqual(EngineStatusMode.answering.dotKind, .busy)

        XCTAssertFalse(EngineStatusMode.loading.isUp)
        XCTAssertTrue(EngineStatusMode.loading.isLoading)
        XCTAssertEqual(EngineStatusMode.loading.dotKind, .busy)

        XCTAssertFalse(EngineStatusMode.stopped.isUp)
        XCTAssertFalse(EngineStatusMode.stopped.isLoading)
        XCTAssertEqual(EngineStatusMode.stopped.dotKind, .stopped)

        XCTAssertFalse(EngineStatusMode.failed("boom").isUp)
        XCTAssertFalse(EngineStatusMode.failed("boom").isLoading)
        XCTAssertEqual(EngineStatusMode.failed("boom").dotKind, .failed)
    }

    func testContextCapRestartDetectionPureHelper() {
        XCTAssertFalse(
            MalmStore.needsRestartForContextCap(
                isConnected: false,
                isManagingDaemon: true,
                activeServerCtx: 65536,
                configuredCtx: 32768
            )
        )
        XCTAssertFalse(
            MalmStore.needsRestartForContextCap(
                isConnected: true,
                isManagingDaemon: false,
                activeServerCtx: 65536,
                configuredCtx: 32768
            )
        )
        XCTAssertFalse(
            MalmStore.needsRestartForContextCap(
                isConnected: true,
                isManagingDaemon: true,
                activeServerCtx: 65536,
                configuredCtx: 65536
            )
        )
        XCTAssertFalse(
            MalmStore.needsRestartForContextCap(
                isConnected: true,
                isManagingDaemon: true,
                activeServerCtx: nil,
                configuredCtx: 32768
            )
        )
        XCTAssertTrue(
            MalmStore.needsRestartForContextCap(
                isConnected: true,
                isManagingDaemon: true,
                activeServerCtx: 65536,
                configuredCtx: 32768
            )
        )
    }

    func testFormatContextCapLabel() {
        XCTAssertEqual(MalmStore.formatContextCapLabel(4096), "4K")
        XCTAssertEqual(MalmStore.formatContextCapLabel(8192), "8K")
        XCTAssertEqual(MalmStore.formatContextCapLabel(16384), "16K")
        XCTAssertEqual(MalmStore.formatContextCapLabel(32768), "32K")
        XCTAssertEqual(MalmStore.formatContextCapLabel(65536), "64K")
        XCTAssertEqual(MalmStore.formatContextCapLabel(12000), "12 000")
    }

    func testActiveServerDefaultReasoningResolution() {
        XCTAssertEqual(
            MalmStore.resolveActiveServerDefaultReasoningEffort(
                isConnected: false,
                isUpdatingServerConfig: false,
                serverReportedRaw: "high",
                localDefault: .low
            ),
            .low
        )
        XCTAssertEqual(
            MalmStore.resolveActiveServerDefaultReasoningEffort(
                isConnected: true,
                isUpdatingServerConfig: false,
                serverReportedRaw: "xhigh",
                localDefault: .off
            ),
            .xhigh
        )
        XCTAssertEqual(
            MalmStore.resolveActiveServerDefaultReasoningEffort(
                isConnected: true,
                isUpdatingServerConfig: true,
                serverReportedRaw: "off",
                localDefault: .high
            ),
            .high
        )
        XCTAssertEqual(
            MalmStore.resolveActiveServerDefaultReasoningEffort(
                isConnected: true,
                isUpdatingServerConfig: false,
                serverReportedRaw: "unknown_value",
                localDefault: .low
            ),
            .low
        )
    }

    @MainActor
    func testMalmStoreContextCapAndDefaultReasoningLifecycleAndPersistence() throws {
        let (ud, suite) = makeIsolatedDefaults()
        defer { ud.removePersistentDomain(forName: suite) }
        let (dir, chatsURL) = try makeTempChatsURL()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = MalmStore(
            userDefaults: ud,
            chatsFileURL: chatsURL,
            startBackgroundTasks: false
        )

        // Defaults match server defaults
        XCTAssertEqual(store.configuredCtx, 65536)
        XCTAssertEqual(store.contextLimit, 65536)
        XCTAssertEqual(store.serverDefaultReasoningEffort, .off)
        XCTAssertEqual(store.activeServerDefaultReasoningEffort, .off)
        XCTAssertEqual(store.reasoningEffort, .high) // per-chat reasoning default remains independent
        XCTAssertFalse(store.needsRestartForContextCap)

        // Simulate connected managed daemon with 64K ctx and "off" default reasoning
        let statsJSON = """
        {
          "status": "ready",
          "engine": "malm",
          "version": "0.9.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "max_ctx": 65536,
          "decode_tok_s": 160.0,
          "prefill_tok_s": 390.0,
          "ttft_ms": 250.0,
          "engram_hit_rate": 0.0,
          "mtp_accept_rate": 0.7,
          "total_requests": 1,
          "total_tokens": 50,
          "reasoning_effort_default": "low"
        }
        """
        store.stats = try JSONDecoder().decode(EngineStats.self, from: Data(statsJSON.utf8))
        store.engineMode = .ready
        store.isManagingDaemon = true

        XCTAssertEqual(store.activeServerDefaultReasoningEffort, .low)
        XCTAssertFalse(store.needsRestartForContextCap)

        // Change configured context cap to 32K -> triggers restart hint
        store.configuredCtx = 32768
        XCTAssertTrue(store.needsRestartForContextCap)
        XCTAssertEqual(store.contextLimit, 65536) // active server still at 64K

        // Switching to external server hides restart-needed flag
        store.isManagingDaemon = false
        XCTAssertFalse(store.needsRestartForContextCap)

        // Update server default reasoning while disconnected persists without altering per-chat reasoning
        store.engineMode = .stopped
        store.updateServerDefaultReasoningEffort(.xhigh)
        XCTAssertEqual(store.serverDefaultReasoningEffort, .xhigh)
        XCTAssertEqual(store.activeServerDefaultReasoningEffort, .xhigh)
        XCTAssertEqual(store.reasoningEffort, .high)

        // Reloading store from same UserDefaults restores both preferences
        let reloaded = MalmStore(
            userDefaults: ud,
            chatsFileURL: chatsURL,
            startBackgroundTasks: false
        )
        XCTAssertEqual(reloaded.configuredCtx, 32768)
        XCTAssertEqual(reloaded.serverDefaultReasoningEffort, .xhigh)
        XCTAssertEqual(reloaded.contextLimit, 32768)

        // estimateDraftTokens counts systemPrompt on Turn 1 only, not double-counted on Turn 2+
        store.systemPrompt = String(repeating: "s", count: 400) // ~100 tokens
        store.turns = []
        let turn1Est = store.estimateDraftTokens(draft: "hello world", files: [])
        store.turns = [ChatTurn(userPrompt: "hi")]
        let turn2Est = store.estimateDraftTokens(draft: "hello world", files: [])
        XCTAssertGreaterThan(turn1Est, turn2Est + 50)

        // Huge UInt64 values from an untrusted/corrupt server JSON MUST clamp safely instead of trapping (R6-9)
        let hugeStatsJSON = """
        {
          "status": "generating",
          "engine": "malm",
          "version": "0.9.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "idle_unpin_sec": 18446744073709551615,
          "max_ctx": 18446744073709551615,
          "decode_tok_s": 160.0,
          "prefill_tok_s": 390.0,
          "ttft_ms": 250.0,
          "engram_hit_rate": 0.0,
          "mtp_accept_rate": 0.7,
          "total_requests": 1,
          "total_tokens": 18446744073709551615,
          "queued_requests": 18446744073709551615,
          "active_slots": 18446744073709551615
        }
        """
        let hugeStats = try JSONDecoder().decode(EngineStats.self, from: Data(hugeStatsJSON.utf8))
        XCTAssertEqual(hugeStats.ctxLimit, Int.max)
        store.stats = hugeStats
        store.engineMode = .answering
        XCTAssertEqual(store.queuedRequestsCount, Int.max)
        XCTAssertEqual(store.activeSlotsCount, Int.max)
        XCTAssertEqual(store.activeIdleUnpinSec, Int.max)
        XCTAssertTrue(store.engineMode.isUp)
    }

    @MainActor
    func testApplyConfigResponseUpdatesLiveStatsAndClearsRestartHint() throws {
        let (ud, suite) = makeIsolatedDefaults()
        defer { ud.removePersistentDomain(forName: suite) }
        let (dir, chatsURL) = try makeTempChatsURL()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = MalmStore(
            userDefaults: ud,
            chatsFileURL: chatsURL,
            startBackgroundTasks: false
        )
        let statsJSON = """
        {
          "status": "ready",
          "engine": "malm",
          "version": "0.9.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 24576,
          "max_buffer_mib": 16384,
          "idle_unpin_sec": 60,
          "max_ctx": 65536,
          "decode_tok_s": 160.0,
          "prefill_tok_s": 390.0,
          "ttft_ms": 250.0,
          "engram_hit_rate": 0.0,
          "mtp_accept_rate": 0.7,
          "total_requests": 1,
          "total_tokens": 50,
          "reasoning_effort_default": "off"
        }
        """
        store.stats = try JSONDecoder().decode(EngineStats.self, from: Data(statsJSON.utf8))
        store.engineMode = .ready
        store.isManagingDaemon = true
        store.configuredCtx = 32768
        XCTAssertTrue(store.needsRestartForContextCap)

        store.applyConfigResponse(
            EngineConfigResponse(
                reasoningEffortDefault: "high",
                ctxLimit: 32768,
                idleUnpinSec: 300
            )
        )
        XCTAssertEqual(store.activeServerDefaultReasoningEffort, .high)
        XCTAssertEqual(store.contextLimit, 32768)
        XCTAssertEqual(store.activeIdleUnpinSec, 300)
        XCTAssertFalse(store.needsRestartForContextCap)
    }

    func testSpaceThousandsSeparatorFormatting() {
        XCTAssertEqual(MalmTheme.formatInt(0), "0")
        XCTAssertEqual(MalmTheme.formatInt(999), "999")
        XCTAssertEqual(MalmTheme.formatInt(1024), "1 024")
        XCTAssertEqual(MalmTheme.formatInt(65536), "65 536")
        XCTAssertEqual(MalmTheme.formatUInt64(4096), "4 096")
        XCTAssertEqual(MalmTheme.formatUInt64(1_234_567), "1 234 567")
        XCTAssertEqual(MalmTheme.formatMiBNumber(1024), "1 024")
        XCTAssertEqual(MalmTheme.formatMiBNumber(4.5), "4.5")
    }

    @MainActor
    func testMultiSlotStatsTelemetryAndBusyState() throws {
        let (ud, suite) = makeIsolatedDefaults()
        defer { ud.removePersistentDomain(forName: suite) }
        let (dir, chatsURL) = try makeTempChatsURL()
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = MalmStore(
            userDefaults: ud,
            chatsFileURL: chatsURL,
            startBackgroundTasks: false
        )
        let statsJSON = """
        {
          "status": "generating",
          "engine": "malm",
          "version": "0.6.0",
          "backend": "qwen4-metal3",
          "model": "qwen4-35b-a3b",
          "gpu_name": "Apple M2 Max",
          "working_set_mib": 21845,
          "max_buffer_mib": 16384,
          "max_ctx": 65536,
          "decode_tok_s": 72.5,
          "prefill_tok_s": 1200.0,
          "ttft_ms": 180.0,
          "engram_hit_rate": 0.15,
          "mtp_accept_rate": 0.65,
          "total_requests": 4,
          "total_tokens": 500,
          "queued_requests": 1,
          "active_slots": 3,
          "aggregate_decode_tok_s": 241.6
        }
        """
        store.stats = try JSONDecoder().decode(EngineStats.self, from: Data(statsJSON.utf8))
        store.engineMode = .ready

        XCTAssertEqual(store.activeSlotsCount, 3)
        XCTAssertEqual(store.aggregateDecodeTokS, 241.6, accuracy: 0.01)
        XCTAssertTrue(store.isBusy)
        XCTAssertEqual(store.footerDotKind, .busy)
        XCTAssertEqual(store.menuStatusTitle, "Engine answering (3 slots)")
        XCTAssertEqual(store.liveActivityText, "3 slots · 242 tok/s · 1 queued")
        XCTAssertEqual(store.liveActivityCompactText, "3× · 242 tok/s · +1")
    }
}
