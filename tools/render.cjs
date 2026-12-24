// node tools/render.cjs <svg> <png> [width]   renders one figure to PNG with sharp (no browser)
const sharp = require(process.env.SHARP_PATH || 'sharp');
const [,, src, out, w] = process.argv;
sharp(src, { density: 144 }).resize({ width: parseInt(w || '1280') }).png().toFile(out).then(() => console.log('ok', out));
