// Usage: node scripts/benchmark.mjs VOICE_ID
const origin = process.env.CHATTERBOX_URL || 'http://127.0.0.1:8787';
const voice=process.argv[2] || 'default';
console.log(await (await fetch(origin+'/health')).json());
for(let run=0;run<4;run++) {
  const text="Good morning! The first light is falling across the water, and the whole coast is waking up.";
  const start=performance.now();
  const res=await fetch(origin+'/v1/speech',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text,voice,seed:42})});
  if(!res.ok)throw Error(await res.text());
  await res.arrayBuffer();
  const seconds=Number(res.headers.get('x-audio-seconds'));
  const elapsed=(performance.now()-start)/1000;
  console.log(JSON.stringify({run,seconds,elapsed,rtf:elapsed/seconds}));
}
