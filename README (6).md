
# Bumblebeat — Heart-Sound Stability (v2.3)

**Wellness feedback only — not diagnosis.** You vs You with:
- **Aligned cycle template** (cross-correlation + iterative refinement)
- **Multi-rank PCA whitening** of residuals (Mahalanobis distance in PCA space)
- **Residual energy** delta vs your baseline
- **Spectral whitening** distance (per-dimension z-scored band features)
- **Murmur band (150–600 Hz) delta**
- Calibrated scoring with **gates** when residual or murmur deltas are notable
- Debug line shows which gates fired; details printed with 6 decimals

## Files
- `bumblebeat_streamlit_app_v2_3.py`
- `requirements.txt`

## Run locally
```bash
pip install -r requirements.txt
streamlit run bumblebeat_streamlit_app_v2_3.py
```

## Deploy on Streamlit Cloud
1. Push files to GitHub.
2. Streamlit → Community Cloud → New app → main file `bumblebeat_streamlit_app_v2_3.py`.
3. Deploy.

## Notes
- After upgrading, **rebuild your baseline** (3 WAVs) so the token includes the new whitening model.
- Token contains: template `T`, residual PCA (`mu_r`, `Vt_k`, `vars_k`), baseline residual `rr0_med`, spectral whitening stats (`spec_mu`, `spec_sd`), murmur baseline, and optional calibration.
