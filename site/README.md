# EctoQuant web page

`EctoQuant/index.html` is the static EctoQuant page, hosted at `https://ectospace.com/EctoQuant/`.

- **View:** open `site/EctoQuant/index.html` in a browser. No server or build step is needed.
- **Numbers:** every number comes from `EctoQuant/data.js`, which `python3 -B site/build_data.py` writes from the
  repository's result files. Values not measured yet show as "pending". On a checkout without `models/`, the file
  size is taken from the previous `data.js`, so it does not change.
- **Cartridges tab:** `cartridges.html`, with `cart.css` and `cart.js`. `cart.js` animates the LoRA and cartridge
  comparison; when the visitor's system asks for reduced motion it waits for the Play button. Its listening block plays
  `assets/audio/<clip>-<arm>.mp3`, where clip is `nocturne`, `virtuosic` or `waltz` and arm is `base`, `lora` or `plate`
  (nine files). Missing files are detected in the browser: their buttons stay off, and with none present the block
  says so instead of showing empty players.
- **Files:** `index.html` (text and layout), `figures.js` and `page.js` (charts, animations, navigation), `data.js`
  (generated), and `figures.css`, `styles.css`, `assets/` (the shared ectospace.com stylesheet, logo and fonts, so the
  page looks right offline).
