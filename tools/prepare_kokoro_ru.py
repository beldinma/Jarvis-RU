"""Experimental Kokoro RU package. Run on CI; fail before APK if synthesis fails."""
import json
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
import numpy as np
import onnx
import sherpa_onnx
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO = "zaakirio/kokoro-ru"
REV = "d649c57"
OUT = Path("app/src/main/assets/kokoro-ru-dima.tar.bz2")
def hf(path):
    return Path(hf_hub_download(REPO, path, revision=REV))

with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    pack = root / "kokoro-ru-dima"
    pack.mkdir()
    model = onnx.load(hf("onnx/model_dima_quantized.onnx"))
    assert [i.name for i in model.graph.input] == ["input_ids", "style", "speed"] or [i.name for i in model.graph.input] == ["tokens", "style", "speed"], [i.name for i in model.graph.input]
    metadata = dict(model_type="kokoro", language="Russian", has_espeak="1",
                    sample_rate="24000", version="2", voice="ru", style_dim="510,1,256",
                    n_speakers="1", id2speaker="0->dima", speaker2id="dima->0",
                    speaker_names="dima", model_url="https://huggingface.co/zaakirio/kokoro-ru",
                    comment="Kokoro RU Dima, experimental sherpa adapter")
    onnx.helper.set_model_props(model, metadata)
    onnx.save(model, pack / "model.int8.onnx")
    voice = np.fromfile(hf("voices/dima.bin"), dtype="<f4")
    assert voice.size == 510 * 256 and np.isfinite(voice).all()
    voice.tofile(pack / "voices.bin")
    vocab = json.loads(hf("kokoro-config.json").read_text(encoding="utf-8"))["vocab"]
    assert vocab[" "] == 16 and len(vocab) > 50
    (pack / "tokens.txt").write_text("<pad> 0\n" + "".join(f"{token} {idx}\n" for token, idx in sorted(vocab.items(), key=lambda x:x[1])), encoding="utf-8")
    # Use the same espeak data as the current Android engine; only copy its data files.
    archive = root / "base.tar.bz2"
    urllib.request.urlretrieve("https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2", archive)
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            bits = Path(member.name).parts
            if len(bits) < 3 or bits[1] != "espeak-ng-data" or not member.isfile() or ".." in bits:
                continue
            dst = pack.joinpath(*bits[1:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, dst.open("wb") as target:
                shutil.copyfileobj(src, target)
    assert (pack / "espeak-ng-data" / "ru_dict").is_file(), "Russian phonemizer missing"
    shutil.copyfile(hf("README.md"), pack / "MODEL_CARD.md")
    cfg = sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(pack / "model.int8.onnx"), voices=str(pack / "voices.bin"),
            tokens=str(pack / "tokens.txt"), data_dir=str(pack / "espeak-ng-data"), lang="ru"),
        num_threads=4), max_num_sentences=1)
    assert cfg.validate()
    tts = sherpa_onnx.OfflineTts(cfg)
    phrases = ["Максим, я на связи. Все системы готовы.", "Температура двигателя девяносто градусов.", "Внимание! Обнаружена ошибка подключения."]
    Path("kokoro-ru-samples").mkdir(exist_ok=True)
    for i, phrase in enumerate(phrases):
        start = time.monotonic()
        result = tts.generate(phrase, sid=0, speed=1.0)
        samples = np.asarray(result.samples)
        assert result.sample_rate == 24000 and samples.size >= 12000 and np.isfinite(samples).all() and np.max(np.abs(samples)) > 0.001
        print(phrase, "seconds", samples.size / 24000, "generation", time.monotonic()-start)
        sf.write(f"kokoro-ru-samples/{i+1}.wav", samples, 24000)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(OUT, "w:bz2") as tar:
        tar.add(pack, arcname=pack.name)
    print("Validated model bundle:", OUT, OUT.stat().st_size)
