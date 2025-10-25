import sharp from 'sharp';
import { NextRequest } from 'next/server';

export const runtime = 'nodejs';

export async function POST(req: NextRequest) {
  const form = await req.formData();
  const file = form.get('image') as File | null;
  const upscaleStr = (form.get('upscale') as string) || '2';
  const brightnessStr = (form.get('brightness') as string) || '1';
  const saturationStr = (form.get('saturation') as string) || '1.05';
  const denoiseStr = (form.get('denoise') as string) || 'false';

  if (!file) {
    return new Response('No file', { status: 400 });
  }

  const upscale = Math.max(1, Math.min(4, parseInt(upscaleStr))) || 2;
  const brightness = Math.max(0.5, Math.min(1.5, parseFloat(brightnessStr)));
  const saturation = Math.max(0.8, Math.min(1.5, parseFloat(saturationStr)));
  const denoise = denoiseStr === 'true';

  const arrayBuffer = await file.arrayBuffer();
  const input = Buffer.from(arrayBuffer);

  try {
    const img = sharp(input, { failOn: 'none' }).rotate();

    const meta = await img.metadata();
    const width = meta.width || 1024;
    const height = meta.height || 1024;

    const resizeWidth = Math.round(width * upscale);
    const resizeHeight = Math.round(height * upscale);

    let pipeline = img
      .resize({ width: resizeWidth, height: resizeHeight, withoutEnlargement: false, fit: 'inside', kernel: sharp.kernel.lanczos3 })
      .modulate({ brightness, saturation })
      .normalize()
      .sharpen();

    if (denoise) {
      pipeline = pipeline.median(3);
    }

    const out = await pipeline.jpeg({ quality: 92, mozjpeg: true }).toBuffer();

    return new Response(out, {
      status: 200,
      headers: {
        'Content-Type': 'image/jpeg',
        'Cache-Control': 'no-store'
      }
    });
  } catch (e) {
    console.error(e);
    return new Response('Processing error', { status: 500 });
  }
}
