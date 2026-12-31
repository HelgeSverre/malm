import XCTest
@testable import MalmApp

final class ChatPersistenceTests: XCTestCase {
    private func makeTempDir() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appending(path: "malm-app-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func testChatTurnBackwardCompatibleDecoding() throws {
        let turnID = UUID()
        let legacyJSON = """
        {
          "id": "\(turnID.uuidString)",
          "userPrompt": "Explain Metal residency"
        }
        """
        let turn = try JSONDecoder().decode(ChatTurn.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(turn.id, turnID)
        XCTAssertEqual(turn.userPrompt, "Explain Metal residency")
        XCTAssertTrue(turn.attachedFiles.isEmpty)
        XCTAssertEqual(turn.reasoning, "")
        XCTAssertEqual(turn.content, "")
        XCTAssertEqual(turn.promptTokens, 0)
        XCTAssertEqual(turn.thinkingTokens, 0)
        XCTAssertEqual(turn.replyTokens, 0)
        XCTAssertNil(turn.ttftSeconds)
        XCTAssertNil(turn.thinkingSeconds)
        XCTAssertNil(turn.decodeTokS)
        XCTAssertNil(turn.mtpAcceptRate)
        XCTAssertFalse(turn.draftingOff)
        XCTAssertFalse(turn.wasStopped)
        XCTAssertFalse(turn.hitReplyLimit)
        XCTAssertNil(turn.errorMessage)
        XCTAssertNil(turn.cachedTokens)
        XCTAssertNil(turn.cacheSource)
        XCTAssertNil(turn.tokensPerStep)
        XCTAssertNil(turn.drafterUsed)
        XCTAssertNil(turn.finishReason)
        XCTAssertNil(turn.requestedMaxTokens)
    }

    func testAttachedTextFileBackwardCompatibleDecoding() throws {
        let fileID = UUID()
        let legacyJSON = """
        {
          "id": "\(fileID.uuidString)",
          "filename": "notes.txt",
          "byteCount": 40,
          "content": "hello world"
        }
        """
        let file = try JSONDecoder().decode(AttachedTextFile.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(file.id, fileID)
        XCTAssertEqual(file.filename, "notes.txt")
        XCTAssertEqual(file.byteCount, 40)
        XCTAssertEqual(file.content, "hello world")
        XCTAssertFalse(file.isImage)
        XCTAssertNil(file.mimeType)
        XCTAssertNil(file.imageBase64)
        XCTAssertNil(file.imageWidth)
        XCTAssertNil(file.imageHeight)
    }

    func testChatSessionBackwardCompatibleDecodingAndRoundTrip() throws {
        let sessionID = UUID()
        let legacyJSON = """
        {
          "id": "\(sessionID.uuidString)"
        }
        """
        let legacy = try JSONDecoder().decode(ChatSession.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(legacy.id, sessionID)
        XCTAssertEqual(legacy.title, "New chat")
        XCTAssertEqual(legacy.updatedAt, Date(timeIntervalSince1970: 0))
        XCTAssertTrue(legacy.turns.isEmpty)

        let fullTurn = ChatTurn(
            userPrompt: "Summarize",
            attachedFiles: [
                AttachedTextFile(filename: "main.swift", byteCount: 24, content: "print(1)"),
                AttachedTextFile(
                    imageFilename: "shot.png",
                    byteCount: 120,
                    mimeType: "image/png",
                    imageBase64: "AAAA",
                    width: 64,
                    height: 64
                ),
            ],
            reasoning: "Thinking...",
            content: "Done.",
            promptTokens: 80,
            thinkingTokens: 12,
            replyTokens: 5,
            ttftSeconds: 0.42,
            thinkingSeconds: 0.3,
            decodeTokS: 145.5,
            mtpAcceptRate: 0.72,
            cachedTokens: 64,
            cacheSource: "ram",
            tokensPerStep: 2.3,
            drafterUsed: "dflash2+hybrid",
            finishReason: "stop",
            requestedMaxTokens: 2048
        )
        let session = ChatSession(title: "Test Session", updatedAt: Date(timeIntervalSince1970: 1_700_000_000), turns: [fullTurn])
        let encoded = try JSONEncoder().encode([session])
        let decoded = try JSONDecoder().decode([ChatSession].self, from: encoded)
        XCTAssertEqual(decoded, [session])
    }

    func testChatsStorageLoadEmptyAndSortedRoundTrip() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")

        XCTAssertEqual(ChatHistoryStorage.load(from: fileURL), .empty)

        let older = ChatSession(title: "Older", updatedAt: Date(timeIntervalSince1970: 1000))
        let newer = ChatSession(title: "Newer", updatedAt: Date(timeIntervalSince1970: 2000))
        try ChatHistoryStorage.save([older, newer], to: fileURL, persistenceBlocked: false)

        if case .loaded(let loaded) = ChatHistoryStorage.load(from: fileURL) {
            XCTAssertEqual(loaded.map(\.title), ["Newer", "Older"])
        } else {
            XCTFail("Expected .loaded result")
        }
    }

    func testChatsStorageCorruptFileIsBackedUpBeforeOverwrite() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")

        let corruptPayload = Data("{not valid json — preserve me!".utf8)
        try corruptPayload.write(to: fileURL)

        let fixedDate = Date(timeIntervalSince1970: 1_750_000_000)
        let result = ChatHistoryStorage.load(from: fileURL, now: fixedDate)

        guard case .backedUpCorrupt(let backupURL, _) = result else {
            XCTFail("Expected .backedUpCorrupt, got \(result)")
            return
        }

        XCTAssertEqual(backupURL.lastPathComponent, "chats.backup-1750000000.json")
        XCTAssertFalse(FileManager.default.fileExists(atPath: fileURL.path))
        XCTAssertEqual(try Data(contentsOf: backupURL), corruptPayload)

        let replacement = [ChatSession(title: "Fresh", updatedAt: fixedDate)]
        try ChatHistoryStorage.save(replacement, to: fileURL, persistenceBlocked: false)

        XCTAssertEqual(try Data(contentsOf: backupURL), corruptPayload)
        if case .loaded(let loaded) = ChatHistoryStorage.load(from: fileURL) {
            XCTAssertEqual(loaded.map(\.title), ["Fresh"])
        } else {
            XCTFail("Expected fresh chats.json to load after backup")
        }
    }

    func testChatsStorageBackupCollisionUsesSuffix() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")
        let fixedDate = Date(timeIntervalSince1970: 1_750_000_123)

        let firstBackup = dir.appending(path: "chats.backup-1750000123.json")
        try Data("first-backup".utf8).write(to: firstBackup)
        try Data("second-corrupt".utf8).write(to: fileURL)

        let result = ChatHistoryStorage.load(from: fileURL, now: fixedDate)
        guard case .backedUpCorrupt(let backupURL, _) = result else {
            XCTFail("Expected .backedUpCorrupt, got \(result)")
            return
        }
        XCTAssertEqual(backupURL.lastPathComponent, "chats.backup-1750000123-1.json")
        XCTAssertEqual(try Data(contentsOf: firstBackup), Data("first-backup".utf8))
        XCTAssertEqual(try Data(contentsOf: backupURL), Data("second-corrupt".utf8))
    }

    func testChatsStorageBlockedPersistenceDoesNotOverwriteExistingFile() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")

        let original = Data("unreadable-future-schema".utf8)
        try original.write(to: fileURL)

        try ChatHistoryStorage.save(
            [ChatSession(title: "ShouldNotWrite")],
            to: fileURL,
            persistenceBlocked: true
        )

        XCTAssertEqual(try Data(contentsOf: fileURL), original)
    }

    @MainActor
    func testMalmStoreBacksUpMalformedChatsInIsolatedTempDir() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")
        let suiteName = "malm.test.\(UUID().uuidString)"
        let ud = UserDefaults(suiteName: suiteName)!
        defer { ud.removePersistentDomain(forName: suiteName) }

        let malformed = Data("[{\"bad\": true}]".utf8)
        try malformed.write(to: fileURL)

        let store = MalmStore(
            userDefaults: ud,
            chatsFileURL: fileURL,
            startBackgroundTasks: false
        )
        XCTAssertTrue(store.savedChats.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fileURL.path))

        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let backups = files.filter { $0.lastPathComponent.hasPrefix("chats.backup-") }
        XCTAssertEqual(backups.count, 1)
        XCTAssertEqual(try Data(contentsOf: backups[0]), malformed)
    }

    @MainActor
    func testClearHistoryRunsAfterPendingSavesAndAllowsNewChats() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")
        let suiteName = "malm.test.\(UUID().uuidString)"
        let ud = UserDefaults(suiteName: suiteName)!
        defer { ud.removePersistentDomain(forName: suiteName) }
        let store = MalmStore(userDefaults: ud, chatsFileURL: fileURL, startBackgroundTasks: false)
        let queue = try XCTUnwrap(Mirror(reflecting: store).children.first(where: { $0.label == "persistQueue" })?.value as? DispatchQueue)
        queue.suspend()
        store.turns = [ChatTurn(userPrompt: "private history", content: "must stay deleted")]
        store.startNewChat()
        store.clearAllSavedChats()
        XCTAssertTrue(store.savedChats.isEmpty)
        queue.resume()
        queue.sync {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: fileURL.path))

        store.turns = [ChatTurn(userPrompt: "new conversation", content: "keep this")]
        store.startNewChat()
        queue.sync {}
        guard case .loaded(let saved) = ChatHistoryStorage.load(from: fileURL) else {
            XCTFail("Expected the new conversation to persist")
            return
        }
        XCTAssertEqual(saved.count, 1)
        XCTAssertEqual(saved[0].turns[0].userPrompt, "new conversation")
    }

    func testChatsStorageUnreadableFileReturnsReadFailedWithoutRenaming() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(path: "chats.json")
        let payload = Data("[]".utf8)
        try payload.write(to: fileURL)
        try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: fileURL.path)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
        }

        let result = ChatHistoryStorage.load(from: fileURL)
        guard case .readFailed = result else {
            XCTFail("Expected .readFailed for chmod 000 chats.json, got \(result)")
            return
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileURL.path))
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        XCTAssertFalse(files.contains { $0.lastPathComponent.hasPrefix("chats.backup-") })
    }

    func testTextFileLoaderRejectsSpecialDeviceAndOversizedFiles() throws {
        let devZero = URL(fileURLWithPath: "/dev/zero")
        switch TextFileLoader.readRegularFileData(url: devZero, maxBytes: 1024) {
        case .failure:
            break
        case .success:
            XCTFail("Expected /dev/zero to be rejected as non-regular file")
        }

        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let bigURL = dir.appending(path: "big.txt")
        try Data(repeating: 0x41, count: 2048).write(to: bigURL)
        switch TextFileLoader.readRegularFileData(url: bigURL, maxBytes: 512) {
        case .failure(let reason):
            XCTAssertTrue(reason.contains("too large"))
        case .success:
            XCTFail("Expected oversized file to be rejected")
        }
    }
}
