// Short wooden clicks for moves and captures, made on the spot with WebAudio.

let ctx = null;

function click(freq, gain, decay) {
  ctx ??= new AudioContext();
  if (ctx.state === 'suspended') ctx.resume();
  const t = ctx.currentTime;
  const n = Math.floor(ctx.sampleRate * decay);
  const buf = ctx.createBuffer(1, n, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < n; i++) data[i] = (Math.random() * 2 - 1) * (1 - i / n) ** 3;
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const band = ctx.createBiquadFilter();
  band.type = 'bandpass';
  band.frequency.value = freq;
  band.Q.value = 3.5;
  const g = ctx.createGain();
  g.gain.setValueAtTime(gain, t);
  g.gain.exponentialRampToValueAtTime(0.001, t + decay);
  src.connect(band).connect(g).connect(ctx.destination);
  src.start(t);
}

export const sound = {
  enabled: true,
  play(kind) {
    if (!this.enabled) return;
    try {
      if (kind === 'capture') {
        click(1250, 1.4, 0.09);
        setTimeout(() => click(900, 0.9, 0.07), 35);
      } else if (kind === 'end') {
        click(700, 1.1, 0.16);
      } else click(1500, 1.1, 0.07);
    } catch {
      // no audio
    }
  },
};
