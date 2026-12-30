import * as assert from "assert";
import { Document, LanguageServer } from "./harness";
import {
  ErrorCodes,
  InlayHintRequest,
  ResponseError,
} from "vscode-languageserver-protocol";

describe("inlay hints", function () {
  let server: LanguageServer;

  beforeEach("start and connect to language server", async () => {
    server = new LanguageServer();
    await server.initialize();
  });

  afterEach("stop language server", async () => {
    await server.stop();
  });

  it("rejects a range that ends past the end of the document", async function () {
    let doc = new Document(
      server,
      "test:///range_past_end.mojo",
      `
def main():
    var x = 1
`
    );
    await doc.open();
    await doc.diagnostics();

    const request = server.connection.sendRequest(InlayHintRequest.type, {
      textDocument: { uri: doc.uri },
      range: {
        start: { line: 0, character: 0 },
        end: { line: 50, character: 0 },
      },
    });

    await assert.rejects(request, (err: ResponseError<unknown>) => {
      assert.strictEqual(
        err.code,
        ErrorCodes.InvalidRequest,
        `expected InvalidRequest (-32600), got ${err.code}: ${err.message}`
      );
      return true;
    });
  });
});
