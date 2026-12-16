# Dataset notes

## Selected source

AH&AITD – Arslan’s Human and AI Text Database, Figshare article 29144348, version 1: <https://doi.org/10.6084/m9.figshare.29144348.v1>. Its record lists a CC BY 4.0 licence and describes 5,790 human-written and 5,790 AI-generated examples across multiple sources. Human labels are the publisher's `human-written`; AI labels are `ai-generated`. The spreadsheet includes `text`, `source`, `label_name`, and `label_id`; preparation uses the named label, not the numeric ID.

The AI-labelled source categories include paraphrase models. This project includes those rewritten texts in the AI-generated class and reports that definition. The dataset has no documented paired-example identifiers, so this project removes exact normalized duplicates and holds all rows from the `gpt-4` source category out of training and validation. This is not a claim that other GPT-4 versions or all unseen generators have been tested.

## Download

The raw spreadsheet is not stored in Git. From the project root in PowerShell:

```powershell
New-Item -ItemType Directory -Force datasets\raw | Out-Null
Invoke-WebRequest -Uri 'https://ndownloader.figshare.com/files/54804839' -OutFile 'datasets\raw\ah_aitd_v1.xlsx'
$expected = '55F3D63B9C3FECFD9807FDD4B5473D3B'
$actual = (Get-FileHash -Algorithm MD5 'datasets\raw\ah_aitd_v1.xlsx').Hash
if ($actual -ne $expected) { throw "Dataset checksum mismatch: $actual" }
.\.venv\Scripts\python.exe backend\scripts\prepare_dataset.py
```

The public Figshare record currently describes 11,580 examples and lists CC BY 4.0. Retain attribution when reusing the data and verify the record's terms yourself for any redistribution or publication. Source: <https://figshare.com/articles/dataset/AH_AITD_Arslan_s_Human_and_AI_Text_Database/29144348>.

## Limitations

The human and AI texts have different source distributions. A detector can exploit topics, collection source, or writing style instead of authorship. The workbook does not document paired prompts or exact generator versions. Text longer than the app's 10,000-character limit is excluded, and exact repeats are removed. The held-out GPT-4 source test measures only that source category in this dataset; this small baseline is not suitable for high-stakes authorship decisions.

## Separate multi-generator experiment: L2R v3

The multi-generator experiment is a separate dataset and report; it does not replace AH&AITD or the earlier GPT-4 held-out result. It uses the authors' L2R data repository, pinned to commit `2e0f258faa442b26ff3d28aeddcb13323b6496e3` ([paper](https://aclanthology.org/2025.acl-long.322/), [data repository](https://github.com/ranhli/l2r_data)). The repository is marked CC BY 3.0. The paper describes paired human passages and generations from GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct across topic domains. The data does not supply immutable provider model-version identifiers beyond those names.

Preparation uses only 13 domains whose original-source licenses are clearly listed by the paper as CC0, CC BY/BY-SA, MIT, or Apache 2.0: ArtCulture, Business, Code, EducationMaterial, Environmental, FoodCusine, GovernmentPublic, LegalDocument, LiteratureCreativeWriting, MedicalText, NewsArticle, TechnicalWriting, and TravelTourism. It excludes AcademicResearch because the paper lists “various CC licenses” and the text files do not retain the row-level license information needed to verify compatibility. It also excludes domains with non-commercial, platform-specific, or unclear reuse terms. The repository license does not necessarily replace the original domain license, so check the paper's license table and source terms before redistribution. Retain both dataset and original-source attribution.

The preparation command pins the exact archive commit and verifies its SHA-256 before extraction. It preserves source/model labels, maps the paper's `GPT-3-Turbo` filename to GPT-3.5 Turbo and `Llama-3-70B` to Llama-3-70B-Instruct, removes exact duplicates and conflicting exact text labels, and filters near-duplicate groups with a 3-word-shingle MinHash estimate at Jaccard 0.92. Human and AI rows are not assumed to be paired by array index because some files have missing rows and the repository does not provide a common stable example ID.

To prevent shared-domain leakage, entire domains are assigned to fixed groups: train uses ArtCulture, Business, Code, EducationMaterial, Environmental, FoodCusine, GovernmentPublic, LegalDocument, and MedicalText; validation uses NewsArticle and TravelTourism; test uses LiteratureCreativeWriting and TechnicalWriting. The training subset keeps all human examples and down-samples AI rows evenly across the four generator labels using seed 42. Validation and test examples remain complete. Counts before and after balancing are written to `datasets\processed\multigenerator_l2r_v3\preparation_manifest.json`. The test domains are unchanged from the earlier pilot; the prepared test CSV is byte-identical. Because held-out sources and held-out domains are combined in the test, LOGO results reflect both generator and domain shift. This is not an isolated generator-only effect.

Only four AI generator families are labeled in this experiment: GPT-3.5 Turbo, GPT-4o, Gemini 1.5 Pro, and Llama 3 70B Instruct. Claude, Copilot, DeepSeek, Mistral, Perplexity, and current model releases remain unsupported. A separate source classifier is trained only for the four labeled classes and its scores are uncalibrated estimates, not proof of the source.
