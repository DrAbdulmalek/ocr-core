# HunyuanOCR local VLM adapter

This integration adds an optional engine adapter; it does **not** bundle model
weights, install the upstream training stack, or start an inference server.

## Supported deployment shape

Use Tencent's official HunyuanOCR checkpoint with an OpenAI-compatible local
server such as the upstream `llama.cpp` `llama-server` path documented by
Tencent. The adapter defaults to:

- Base URL: `http://127.0.0.1:8080/v1`
- Model alias: `HYVL`
- Request: `POST /chat/completions` with a base64 data-URL image
- Readiness probe: `GET /models`

The model must already be converted to a compatible GGUF checkpoint and
served with the matching multimodal projector. Follow the upstream
HunyuanOCR documentation for conversion and server flags; those steps are
version-sensitive and are intentionally not duplicated here.

## Use

```python
from ocr_core.engines.hunyuan_vlm import HunyuanVLMEngine

engine = HunyuanVLMEngine(
    base_url="http://127.0.0.1:8080/v1",
    model="HYVL",  # must match the server alias
)
if engine.available():
    result = engine.process_image("document.png")
    if result.ok:
        print(result.text)
```

No additional Python dependency is required by this adapter. It uses the
standard library and the existing `OCRResult` contract. Confidence remains
`0.0` (unknown); the adapter does not invent a confidence score. The returned
text is preserved as text/Markdown in `OCRResult.text`; provider/model and
response identifiers are recorded in `meta`.

## Privacy and safety

- Loopback HTTP endpoints are allowed by default.
- Non-loopback endpoints are rejected unless `allow_remote=True` is supplied
  explicitly. Enabling this may transmit document images outside the device;
  do not use it with identifiable patient data unless the destination and
  legal basis have been reviewed.
- The adapter never downloads weights, performs training, or uploads OCR
  outputs to a training pipeline.
- Do not use HunyuanOCR output to automatically correct medication names,
  concentrations, or doses. Clinically consequential fields require
  independent verification.
- PDF rendering remains the responsibility of the existing PDF pipeline.
  This adapter accepts one image per call.

## License notice

HunyuanOCR is distributed under the Tencent Hunyuan Community License, not
under this repository's MIT license. The upstream license text excludes the
European Union, United Kingdom, and South Korea from its territory. Users are
responsible for checking the current license and their actual place of use
before downloading or operating the weights. This adapter's source code does
not grant rights to the model weights.

The upstream license also restricts use of the model or its outputs to improve
other AI models, subject to the agreement's stated exception for Hunyuan and
its derivatives. Keep Hunyuan outputs out of training/fine-tuning datasets for
other OCR models unless Tencent provides written authorization or the license
is changed.

## Evaluation status

The adapter is an integration surface, not evidence of OCR quality. Before
routing production documents to it, benchmark it against existing engines on
public or synthetic data. Include Arabic printed text, tables, mixed Arabic /
Latin documents, and handwriting as separate strata. Track CER/WER, table
structure fidelity, and exact medication/dose error rates. Do not claim
medical handwriting suitability until the dedicated tests support it.
