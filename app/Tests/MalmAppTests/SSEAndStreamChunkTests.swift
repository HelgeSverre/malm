import XCTest
@testable import MalmApp

final class SSEAndStreamChunkTests: XCTestCase {
    func testStreamChunkDecodesNormalDelta() throws {
        let json = """
        {
          "id": "chatcmpl-malm-42",
          "choices": [
            {
              "delta": {
                "reasoning_content": "step 1",
                "content": "hello"
              },
              "finish_reason": null
            }
          ]
        }
        """
        let chunk = try JSONDecoder().decode(StreamChunk.self, from: Data(json.utf8))
        XCTAssertEqual(chunk.id, "chatcmpl-malm-42")
        XCTAssertEqual(chunk.choices?.count, 1)
        XCTAssertEqual(chunk.choices?.first?.delta?.reasoningContent, "step 1")
        XCTAssertEqual(chunk.choices?.first?.delta?.content, "hello")
        XCTAssertNil(chunk.choices?.first?.finishReason)
        XCTAssertNil(chunk.usage)
        XCTAssertNil(chunk.error)
    }

    func testStreamChunkDecodesFinalUsageOnlyWithOmittedDelta() throws {
        let omittedDeltaJSON = """
        {
          "id": "chatcmpl-malm-99",
          "choices": [
            {
              "finish_reason": "stop"
            }
          ],
          "usage": {
            "prompt_tokens": 512,
            "completion_tokens": 128
          }
        }
        """
        let chunk = try JSONDecoder().decode(StreamChunk.self, from: Data(omittedDeltaJSON.utf8))
        XCTAssertEqual(chunk.id, "chatcmpl-malm-99")
        XCTAssertEqual(chunk.choices?.first?.finishReason, "stop")
        XCTAssertNil(chunk.choices?.first?.delta)
        XCTAssertEqual(chunk.usage?.promptTokens, 512)
        XCTAssertEqual(chunk.usage?.completionTokens, 128)

        let emptyChoicesJSON = """
        {
          "id": "chatcmpl-malm-100",
          "choices": [],
          "usage": {
            "prompt_tokens": 1024,
            "completion_tokens": 64
          }
        }
        """
        let usageOnly = try JSONDecoder().decode(StreamChunk.self, from: Data(emptyChoicesJSON.utf8))
        XCTAssertEqual(usageOnly.choices?.isEmpty, true)
        XCTAssertEqual(usageOnly.usage?.promptTokens, 1024)
        XCTAssertEqual(usageOnly.usage?.completionTokens, 64)
    }

    func testParseMalmRequestIDValidAndEdgeCases() {
        XCTAssertEqual(SSEStreamParser.parseMalmRequestID("chatcmpl-malm-0"), 0)
        XCTAssertEqual(SSEStreamParser.parseMalmRequestID("chatcmpl-malm-42"), 42)
        XCTAssertEqual(
            SSEStreamParser.parseMalmRequestID("chatcmpl-malm-18446744073709551615"),
            UInt64.max
        )
        XCTAssertEqual(MalmStore.parseMalmRequestID("chatcmpl-malm-7"), 7)

        XCTAssertNil(SSEStreamParser.parseMalmRequestID(nil))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID(""))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID("chatcmpl-malm-"))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID("chatcmpl-malm-abc"))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID("chatcmpl-malm--5"))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID("chatcmpl-malm-42 "))
        XCTAssertNil(SSEStreamParser.parseMalmRequestID("chatcmpl-other-42"))
    }

    func testSSELineBufferingAcrossChunksAndDone() {
        var parser = SSEStreamParser()

        let part1 = ": keep-alive\r\nevent: message\r\ndata: {\"id\":\"chatcmpl-malm-11\",\"choi"
        let part2 = "ces\":[{\"delta\":{\"content\":\"Hi\"}}]}\r\n\r\ndata: [DONE]\n"

        XCTAssertTrue(parser.feed(part1).isEmpty)

        let events = parser.feed(part2)
        guard events.count == 2 else {
            XCTFail("Expected 2 SSE events, got \(events.count): \(events)")
            return
        }
        if case .chunk(let chunk) = events[0] {
            XCTAssertEqual(chunk.id, "chatcmpl-malm-11")
            XCTAssertEqual(chunk.choices?.first?.delta?.content, "Hi")
        } else {
            XCTFail("Expected .chunk event first, got \(events[0])")
        }
        XCTAssertEqual(events[1], .done)
        XCTAssertTrue(parser.finish().isEmpty)

        // CRLF split right between \r and \n across chunks
        var splitCRLF = SSEStreamParser()
        XCTAssertTrue(splitCRLF.feed("data: [DONE]\r").isEmpty)
        XCTAssertEqual(splitCRLF.feed("\n"), [.done])
        XCTAssertTrue(splitCRLF.finish().isEmpty)
    }

    func testSSETrailingLineWithoutNewlineOnEOF() {
        var chunkParser = SSEStreamParser()
        let trailingChunk = "data: {\"id\":\"chatcmpl-malm-5\",\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}"
        XCTAssertTrue(chunkParser.feed(trailingChunk).isEmpty)

        let flushed = chunkParser.finish()
        XCTAssertEqual(flushed.count, 1)
        if case .chunk(let chunk) = flushed[0] {
            XCTAssertEqual(chunk.id, "chatcmpl-malm-5")
            XCTAssertEqual(chunk.usage?.promptTokens, 10)
            XCTAssertEqual(chunk.usage?.completionTokens, 2)
        } else {
            XCTFail("Expected flushed .chunk on EOF")
        }
        XCTAssertTrue(chunkParser.finish().isEmpty)

        var doneParser = SSEStreamParser()
        XCTAssertTrue(doneParser.feed("data:[DONE]").isEmpty)
        XCTAssertEqual(doneParser.finish(), [.done])
    }

    func testSSEErrorPayloadAndInvalidJSONHandling() {
        var parser = SSEStreamParser()
        let stream = """
        data: {not-json}
        data: {"id":"chatcmpl-malm-77","error":{"message":"Context limit exceeded","type":"invalid_request_error","code":"context_length_exceeded"}}

        """
        let events = parser.feed(stream)
        XCTAssertEqual(events.count, 1)
        XCTAssertEqual(
            events[0],
            .error(
                StreamChunk.StreamError(
                    message: "Context limit exceeded",
                    type: "invalid_request_error",
                    code: "context_length_exceeded"
                ),
                requestID: 77
            )
        )
    }

    func testInlineThinkParserAcrossSplitTags() {
        var parser = InlineThinkParser()
        let step1 = parser.consume("Pre<thi")
        XCTAssertEqual(step1.content, "Pre")
        XCTAssertEqual(step1.reasoning, "")
        XCTAssertFalse(step1.insideThink)

        let step2 = parser.consume("nk>reason")
        XCTAssertEqual(step2.reasoning, "reason")
        XCTAssertEqual(step2.content, "")
        XCTAssertTrue(step2.insideThink)

        let step3 = parser.consume("ing</thi")
        XCTAssertEqual(step3.reasoning, "ing")
        XCTAssertEqual(step3.content, "")
        XCTAssertTrue(step3.insideThink)

        let step4 = parser.consume("nk>Answer")
        XCTAssertEqual(step4.reasoning, "")
        XCTAssertEqual(step4.content, "Answer")
        XCTAssertFalse(step4.insideThink)

        let tail = parser.flush()
        XCTAssertEqual(tail.reasoning, "")
        XCTAssertEqual(tail.content, "")
    }

    func testStreamErrorDecodesNumericCodeAndMarkdownPreservesFencedToolCall() throws {
        let json = """
        {"id":"chatcmpl-malm-88","error":{"message":"Engine error","type":"server_error","code":500}}
        """
        let chunk = try JSONDecoder().decode(StreamChunk.self, from: Data(json.utf8))
        XCTAssertEqual(chunk.error?.code, "500")
        XCTAssertEqual(chunk.error?.type, "server_error")

        let md = """
        Example:
        ```xml
        <tool_call>
        <function=demo></function>
        </tool_call>
        ```
        ~~~text
        <tool_call>inside tilde</tool_call>
        ~~~
        """
        let blocks = MarkdownParser.parse(md)
        XCTAssertFalse(blocks.contains {
            if case .toolCall = $0 { return true }
            return false
        })
        let codeBlocks = blocks.compactMap { block -> String? in
            if case .code(_, let text) = block { return text }
            return nil
        }
        XCTAssertEqual(codeBlocks.count, 2)
        XCTAssertTrue(codeBlocks[0].contains("<tool_call>"))
        XCTAssertTrue(codeBlocks[1].contains("inside tilde"))
    }

    func testMarkdownIgnoresInlineCodeToolCallAndSingleLineBackticks() {
        let md = """
        Inline tag `<tool_call><function=fake></function></tool_call>` and ```<tool_call>inline3``` stay text.

        <tool_call>
        <function=real_tool>
        <parameter=x>1</parameter>
        </function>
        </tool_call>
        """
        let blocks = MarkdownParser.parse(md)
        let toolCalls = blocks.compactMap { block -> String? in
            if case .toolCall(let tc) = block { return tc.functionName }
            return nil
        }
        XCTAssertEqual(toolCalls, ["real_tool"])
    }
}
