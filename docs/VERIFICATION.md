# Verification record

Checked on 8 December 2026. This record describes the independent publishing copy; Desktop originals were inspected read-only.

## Existing tests and functional checks

Python source parses successfully. Notebook code, input preprocessing and the stored HDF5 model configuration were inspected without changing their bytes.

## Checks not established

Dependency installation failed: tensorflow-cpu==2.12.0 has no matching distribution for this Apple Silicon Python 3.10 environment. The Streamlit app, inference and Gemini request were not run. No automated tests are supplied. The sample checkbox cannot work in the publishing tree until permitted sample data is supplied.

## Secrets and privacy review

The owner approved replacing the copied Gemini key with a GEMINI_API_KEY environment lookup. No key value is shown or retained in the publication history. Rotate the prior key. Subject .mat recordings and the insecure development-container settings remain withheld. Code/notebook/model ownership and dataset terms must be confirmed before public release; the runtime installation blocker is explicitly accepted for private review.

Gitleaks scans were supplemented by credential-named literal checks, notebook/source inspection, large-file review and a separate scan of BroFarmAi history. Pattern scanning cannot prove the absence of every secret or private record. No credential was tested against a provider.



## Source preservation

Dependency manifests, model artifacts and notebook bytes are preserved. Application source is preserved apart from the owner-approved key lookup. Other changes are limited to README/documentation, custom SVG assets, genuine screenshots, .gitignore and example environment files. Generated caches/dependencies are excluded. Existing source issues are documented rather than silently repaired. No new license was added.
