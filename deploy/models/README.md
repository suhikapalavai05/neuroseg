Serving models for the hosted demo (Render free tier): only the ResNet34 U-Net, because loading
both models needs ~585 MB and the instance has 512 MB. These are copies of `models/` written by
`python -m neuroseg.export`; the manifest still lists the scratch model, which the API hides
because its files are absent. Refresh with `make deploy-models`.
