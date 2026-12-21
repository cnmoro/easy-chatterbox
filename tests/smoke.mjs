// Run against a live server with Node 20+. Only the temporary copy is deleted.
import assert from 'node:assert/strict';

const origin = process.env.CHATTERBOX_URL || 'http://127.0.0.1:8787';
async function request(path, status=200, init) {
  const res = await fetch(origin+path,init);
  if (res.status !== status) throw Error(path+' returned '+res.status+' '+(await res.text()).slice(0,300));
  return res;
}
function speak(body,status=200) {
  return request('/v1/speech',status,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
}

const health=await (await request('/health')).json();
assert.equal(health.backend,'onnxruntime-cuda');
assert.equal(health.status,'ready');
const spec=await (await request('/openapi.json')).json();
const languages=await (await request('/v1/languages')).json();
assert.equal(Object.keys(languages).length,23);
assert.deepEqual(Object.keys(languages).sort(),spec.components.schemas.Speech.properties.language.enum.sort());
assert.match(await (await request('/swagger-ui/')).text(),/swagger-ui-bundle/);
assert.match(await (await request('/agents.md')).text(),/reference_text/);
await request('/v1/voices/default',409,{method:'DELETE'});
await request('/v1/voices/not-a-voice',404);
await request('/v1/voices',403,{headers:{origin:'https://example.org'}});
await speak({text:'',language:'en'},400);
assert.equal(spec.components.schemas.Speech.properties.text.maxLength,undefined);
await speak({text:'Test',speed:0.5},400);
await speak({text:'Test',sentence_pause_ms:3001},400);
await speak({text:'Test',comma_pause_ms:-1},400);
await speak({text:'Test',language:'zz'},400);
await speak({text:'Test',cfg:2},400);
await speak({text:'Test',voice:'invalid'},404);
const form = new FormData();
form.set('name','Temporary API test');
form.set('audio',await (await request('/v1/voices/default/audio')).blob(),'test.wav');
await request('/v1/voices',400,{method:'POST',body:form});
form.set('reference_text','Temporary reference for the voice pool test.');
const created=await (await request('/v1/voices',201,{method:'POST',body:form})).json();
assert.match(created.id,/^[a-f0-9-]{36}$/);
const path='/v1/voices/'+created.id;
try {
  assert.deepEqual(created,await (await request(path)).json());
  assert.equal(created.reference_text,form.get('reference_text'));
  assert.ok((await (await request('/v1/voices')).json()).some(v=>v.id===created.id));
  const responses=await Promise.all([speak({text:'This is a short test.',voice:created.id,seed:42}),speak({text:'Ready for the next sentence.',cfg:0,seed:42})]);
  for(const res of responses) {
    assert.equal(res.headers.get('content-type'),'audio/wav');
    assert.equal(res.headers.get('x-seed'),'42');
    assert.ok(Number(res.headers.get('x-rtf'))>0);
    const bytes=Buffer.from(await res.arrayBuffer());
    assert.equal(bytes.toString('ascii',0,4),'RIFF');
    assert.equal(bytes.readUInt32LE(24),24000);
    assert.ok(bytes.subarray(44).some(x=>x!==0));
  }
} finally {
  await request(path,204,{method:'DELETE'});
}
await request(path,404);
// Check the actual PCM silence, not just the segment count or the schema.
const passage = 'A manhã começou em silêncio, com uma faixa de luz atravessando a janela. Abri a porta e encontrei uma carta esquecida ao lado do vaso de flores. Reconheci a letra da minha irmã antes mesmo de abrir o envelope. Ela vinha passar o fim de semana em casa e queria que eu preparasse aquele bolo de laranja que a nossa avó fazia aos domingos.';
assert.ok(passage.length>300);
const narration=await speak({text:passage,language:'pt',seed:42,speed:0.9,comma_pause_ms:180,sentence_pause_ms:450});
assert.equal(narration.headers.get('x-segments'),'5');
const recording=await narration.arrayBuffer();
assert.equal(recording.byteLength,Number(narration.headers.get('content-length')));
const pcm=new Int16Array(recording,44);
assert.ok(Math.abs(pcm.length/24000-Number(narration.headers.get('x-audio-seconds')))<0.001);
const gaps=[];
let quiet=0;
for(const sample of pcm) {
  if(sample===0) quiet++;
  else {
    if(quiet>=2400) gaps.push(quiet/24);
    quiet=0;
  }
}
assert.equal(gaps.length,4);
for(const [index,target] of [180,450,450,450].entries()) {
  assert.ok(gaps[index]>=target && gaps[index]<target+25,JSON.stringify(gaps));
}
console.log('API smoke tests passed on '+health.gpu);
