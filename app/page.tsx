"use client";

import { useEffect, useMemo, useRef, useState } from 'react';
import type { CocoSsd } from '@tensorflow-models/coco-ssd';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import * as mobilenet from '@tensorflow-models/mobilenet';
import '@tensorflow/tfjs';
import { createFFmpeg, fetchFile } from '@ffmpeg/ffmpeg';

type Enhanced = { originalUrl: string; enhancedUrl?: string; file: File; detections: string[]; processing: boolean };

const ffmpeg = createFFmpeg({ log: false, corePath: undefined });

function useModels() {
  const [loaded, setLoaded] = useState(false);
  const cocoRef = useRef<CocoSsd | null>(null);
  const mobilenetRef = useRef<mobilenet.MobileNet | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [coco, mobi] = await Promise.all([
          cocoSsd.load({ base: 'lite_mobilenet_v2' }),
          mobilenet.load()
        ]);
        if (!cancelled) {
          cocoRef.current = coco;
          mobilenetRef.current = mobi;
          setLoaded(true);
        }
      } catch (e) {
        console.error('Model load failed', e);
      }
    })();
    return () => { cancelled = true; };
  }, []);

  return { loaded, coco: cocoRef.current, mobilenet: mobilenetRef.current } as const;
}

const FASHION_KEYWORDS = [
  'T-shirt', 'jersey', 'suit', 'gown', 'cardigan', 'sweater', 'jean', 'miniskirt', 'poncho', 'trench coat', 'abaya', 'kimono', 'coat', 'jacket', 'vest', 'skirt', 'dress', 'blazer'
];

const ACCESSORIES_FROM_COCO = new Set(['handbag', 'backpack', 'tie', 'umbrella', 'suitcase']);

export default function HomePage() {
  const [items, setItems] = useState<Enhanced[]>([]);
  const [upscale, setUpscale] = useState<2 | 4>(2);
  const [brightness, setBrightness] = useState(1.0);
  const [saturation, setSaturation] = useState(1.05);
  const [denoise, setDenoise] = useState(false);
  const [videoBlob, setVideoBlob] = useState<Blob | null>(null);
  const [videoProgress, setVideoProgress] = useState(0);
  const { loaded, coco, mobilenet } = useModels();

  const canGenerate = useMemo(() => items.some(i => i.enhancedUrl) && loaded, [items, loaded]);

  const onFiles = async (files: FileList | null) => {
    if (!files) return;
    const arr = Array.from(files).slice(0, 6);
    const newItems: Enhanced[] = arr.map((file) => ({
      originalUrl: URL.createObjectURL(file),
      file,
      detections: [],
      processing: false
    }));
    setItems(prev => [...prev, ...newItems]);
  };

  const runEnhance = async (index: number) => {
    const target = items[index];
    if (!target) return;
    setItems(prev => prev.map((it, i) => i === index ? { ...it, processing: true } : it));

    const form = new FormData();
    form.append('image', target.file);
    form.append('upscale', String(upscale));
    form.append('brightness', String(brightness));
    form.append('saturation', String(saturation));
    form.append('denoise', String(denoise));

    const res = await fetch('/api/enhance', { method: 'POST', body: form });
    if (!res.ok) {
      setItems(prev => prev.map((it, i) => i === index ? { ...it, processing: false } : it));
      alert('Amélioration échouée');
      return;
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);

    setItems(prev => prev.map((it, i) => i === index ? { ...it, enhancedUrl: url, processing: false } : it));

    // Run detection on the enhanced image
    if (loaded && (coco || mobilenet)) {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.src = url;
      await img.decode().catch(() => {});

      const detected: Set<string> = new Set();
      try {
        if (coco) {
          const preds = await coco.detect(img);
          for (const p of preds) {
            if (ACCESSORIES_FROM_COCO.has(p.class)) detected.add(p.class);
          }
        }
      } catch {}
      try {
        if (mobilenet) {
          const preds = await mobilenet.classify(img, 5);
          preds.forEach(p => {
            const match = FASHION_KEYWORDS.find(k => p.className.toLowerCase().includes(k.toLowerCase()));
            if (match) detected.add(match.toLowerCase());
          });
        }
      } catch {}

      setItems(prev => prev.map((it, i) => i === index ? { ...it, detections: Array.from(detected) } : it));
    }
  };

  async function ensureFfmpeg() {
    if (!ffmpeg.isLoaded()) {
      await ffmpeg.load();
    }
  }

  const generateVideo = async () => {
    setVideoBlob(null);
    setVideoProgress(0);

    const sources = items.filter(i => i.enhancedUrl).slice(0, 3);
    if (sources.length === 0) return;

    const canvas = document.createElement('canvas');
    const width = 720; // 720p portrait-ish based on image ratio
    const height = 1280;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d')!;

    const frames: Blob[] = [];

    const captions = [
      'Style authentique',
      'Confort au quotidien',
      'Détails qui font la différence'
    ];

    const fps = 24;
    const secondsPerImage = 4;
    const totalFrames = sources.length * secondsPerImage * fps;

    for (let i = 0; i < sources.length; i++) {
      const src = sources[i];
      const img = await loadImage(src.enhancedUrl!);

      for (let f = 0; f < secondsPerImage * fps; f++) {
        const t = f / (secondsPerImage * fps);
        ctx.fillStyle = '#111';
        ctx.fillRect(0, 0, width, height);

        const scale = 1.05 + t * 0.1; // gentle zoom in
        const iw = img.width * Math.min(width / img.width, height / img.height) * scale;
        const ih = img.height * Math.min(width / img.width, height / img.height) * scale;
        const ix = (width - iw) / 2;
        const iy = (height - ih) / 2;
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, ix, iy, iw, ih);
        ctx.restore();

        // overlay gradient
        const grad = ctx.createLinearGradient(0, height - 300, 0, height);
        grad.addColorStop(0, 'rgba(0,0,0,0)');
        grad.addColorStop(1, 'rgba(0,0,0,0.6)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, height - 300, width, 300);

        // caption
        ctx.fillStyle = '#fff';
        ctx.font = '600 42px system-ui, -apple-system, Segoe UI, Roboto';
        ctx.textAlign = 'center';
        ctx.fillText(captions[i % captions.length], width / 2, height - 80);

        // subtext from detections
        const desc = (src.detections?.join(', ') || 'Look moderne').toString();
        ctx.font = '400 26px system-ui, -apple-system, Segoe UI, Roboto';
        ctx.fillText(desc, width / 2, height - 40);

        const blob = await new Promise<Blob>(res => canvas.toBlob(b => res(b!), 'image/png'));
        frames.push(blob);
        setVideoProgress(Math.round(((frames.length) / totalFrames) * 50));
      }
    }

    await ensureFfmpeg();

    // write frames
    for (let i = 0; i < frames.length; i++) {
      const name = `frame-${String(i).padStart(4, '0')}.png`;
      await ffmpeg.writeFile(name, await fetchFile(frames[i]));
      if (i % 20 === 0) setVideoProgress(50 + Math.round((i / frames.length) * 40));
    }

    // encode mp4 h264 baseline in yuv420p
    const args = [
      '-framerate', String(fps),
      '-i', 'frame-%04d.png',
      '-vf', 'scale=720:1280,format=yuv420p',
      '-c:v', 'libx264',
      '-preset', 'veryfast',
      '-pix_fmt', 'yuv420p',
      '-movflags', '+faststart',
      'out.mp4'
    ];

    await ffmpeg.exec(args);
    setVideoProgress(95);
    const data = await ffmpeg.readFile('out.mp4');
    const mp4 = new Blob([data as Uint8Array], { type: 'video/mp4' });
    setVideoBlob(mp4);
    setVideoProgress(100);
  };

  return (
    <div className="card">
      <div className="row" style={{justifyContent:'space-between', alignItems:'center'}}>
        <div style={{flex:1,minWidth:280}}>
          <label className="small">Téléverser des images (max 6)</label>
          <input className="input" type="file" accept="image/*" multiple onChange={e => onFiles(e.target.files)} />
        </div>
        <div className="row" style={{gap:'1rem'}}>
          <div>
            <label className="small">Upscale</label>
            <div className="row">
              <button className={`btn ${upscale===2?'':'ghost'}`} onClick={()=>setUpscale(2)}>×2</button>
              <button className={`btn ${upscale===4?'':'ghost'}`} onClick={()=>setUpscale(4)}>×4</button>
            </div>
          </div>
          <div>
            <label className="small">Luminosité {brightness.toFixed(2)}</label>
            <input type="range" min={0.8} max={1.3} step={0.01} value={brightness} onChange={e=>setBrightness(parseFloat(e.target.value))} />
          </div>
          <div>
            <label className="small">Couleurs {saturation.toFixed(2)}</label>
            <input type="range" min={0.9} max={1.3} step={0.01} value={saturation} onChange={e=>setSaturation(parseFloat(e.target.value))} />
          </div>
          <div>
            <label className="small">Débruitage</label>
            <input type="checkbox" checked={denoise} onChange={e=>setDenoise(e.target.checked)} />
          </div>
        </div>
      </div>

      <div className="grid">
        {items.map((it, i) => (
          <div className="card" key={i}>
            <img className="thumb" src={it.enhancedUrl || it.originalUrl} alt="aperçu" />
            <div className="row" style={{justifyContent:'space-between',alignItems:'center'}}>
              <button className="btn" disabled={it.processing} onClick={() => runEnhance(i)}>
                {it.processing ? 'Traitement…' : 'Améliorer'}
              </button>
              {it.enhancedUrl && (
                <a className="btn secondary" href={it.enhancedUrl} download>
                  Télécharger
                </a>
              )}
            </div>
            <div className="row">
              {it.detections.map((d, idx) => (
                <span className="badge" key={idx}>{d}</span>
              ))}
            </div>
          </div>
        ))}
      </div>

      <div className="card">
        <div className="row" style={{alignItems:'center',justifyContent:'space-between'}}>
          <div>
            <div className="small">Créer une courte vidéo UGC (10–12s)</div>
            <div className="progress"><span style={{width: videoProgress+ '%'}} /></div>
          </div>
          <button className="btn" onClick={generateVideo} disabled={!canGenerate}>Générer vidéo</button>
        </div>
        {videoBlob && (
          <div className="row" style={{marginTop:'1rem',alignItems:'center',justifyContent:'space-between'}}>
            <video src={URL.createObjectURL(videoBlob)} controls style={{maxWidth:'100%',borderRadius:12}} />
            <a className="btn secondary" href={URL.createObjectURL(videoBlob)} download="ugc.mp4">Télécharger MP4</a>
          </div>
        )}
      </div>
    </div>
  );
}

function loadImage(url: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}
