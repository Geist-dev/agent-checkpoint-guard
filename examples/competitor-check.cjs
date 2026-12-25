// Optional reproducibility experiment. Run in a disposable copy with
// npm install --no-save --ignore-scripts agent-transcript@0.1.0.
const fs=require("node:fs");
const path=require("node:path");
const {auditTranscript}=require("agent-transcript");
const {fromOpenAIChatMessages,fromAnthropicMessages}=require("agent-transcript/adapters");
for(const [prefix,adapter,target] of [
  ["",fromOpenAIChatMessages,"openai-chat"],
  ["anthropic-",fromAnthropicMessages,"anthropic"]
]) {
  for(const name of ["before","equivalent","swapped"]){
    const fixture=JSON.parse(fs.readFileSync(path.join(__dirname,prefix+name+".json"),"utf8"));
    const adapted=adapter(fixture.messages);
    const result=auditTranscript(adapted.messages,{target});
    console.log(prefix+name,JSON.stringify({
      adapterDiagnostics:adapted.diagnostics?.length,
      replayable:result.replayable,
      diagnostics:result.diagnostics?.map(d=>d.code)
    }));
  }
}
