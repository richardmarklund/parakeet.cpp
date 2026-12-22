# parakeet.cpp

Det här är talmotorn i Ripsa, föreläsningsappen i `~/transkribering`, som
pinnar versionen i `asr-engine.env`. Regler för prestanda- och kvalitetsarbete:

- **Ripsa är målet.** "Snabbare" betyder för Ripsas användare: desktop
  (Windows/Linux, CPU-varianter eller Vulkan), macOS och iOS (Metal), Android
  (CPU, 2 trådar på svaga telefoner) och CUDA-sidovagnen i molnet, inte
  utvecklingsservern. Utgå från hur appen anropar motorn (`docs/parakeet.md`
  i apprepot: live-buffertar upp till 13 s var ~2 s, batchbitar på 32 s,
  q4_0-modeller, hastighetsgränser vid 2,0x och 3,0x realtid) och mät med de
  formerna.
- **Samma modeller.** Ripsa behåller Pianissimo (svenska) och
  parakeet-tdt-0.6b-v2 (engelska), båda q4_0. Föreslå inte modellbyten, andra
  kvantiseringar eller strömmande modellvarianter om inte Richard tar upp det.
  Ändringar som ändrar utdata från samma modell kräver också hans ja; föredra
  bit-identiska ändringar och redovisa de som inte är det.
- **Generella lösningar, och för de långsamma enheterna.** En förbättring ska
  hjälpa brett, inte vara trimmad för telefonen eller datorn på bänken. Säg
  för varje förslag vilka enheter den hjälper och med hur mycket. Den ska
  hjälpa de långsamma: svaga laptop-CPU:er, integrerad grafik, telefoner på 2
  trådar, de som ligger nära 2,0x och 3,0x. Mät där först (Zenbook, Galaxy
  A53), inte på tatooines 3060 Ti. En vinst som bara syns på snabb hårdvara,
  eller bara i live där, redovisas som fynd men föreslås inte. Kontrollera
  Windows (kompilatorn spelar roll) innan något kallas generellt.
- **Vinsten ska motivera ingreppet.** Ange vinsten för ett helt anrop, i
  siffror, tidigt och innan mycket byggs; matmul-nivåns speedup svarar inte
  på frågan. Innan en stor ändring i kod som kommer från upstream (ggml,
  whisper.cpp): uppskatta helhetsvinsten från kodens andel av tiden, säg
  taket och erbjud den minsta versionen med radantal bredvid vinsten.
  Tillägg (ny funktion, nytt anrop) är lättare att bära genom upstream-synkar
  än omskrivningar av befintliga rader.

Vad som redan är undersökt, vad det gav och vad som valdes bort står i
`docs/performance-notes.md`. Läs den innan du föreslår något, och fyll på den
när en undersökning är klar, också när inget mergas.
