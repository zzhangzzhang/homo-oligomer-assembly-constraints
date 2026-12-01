# Interactive Colab notebook

`AF2_query_bias_covariance_masking.ipynb` is adapted from ColabDesign
`af/examples/predict.ipynb` at commit
`3102efae40fb4c1dbe99812c80d8bf43251747df`.

The adapted notebook:

- pins the ColabDesign installation to that commit;
- exposes `query_bias` as a Colab checkbox;
- optionally accepts one user-uploaded covariance-mask matrix;
- validates and previews the matrix before prediction;
- saves the applied matrix and provenance metadata with the run.

## Query-bias checkbox

- Checked: use query one-hot conditioning.
- Unchecked: use the position-specific MSA profile.

Changing this setting causes the notebook to rebuild the model configuration.

## Custom covariance mask

Enable `use_covariance_mask` in the `prep_model` form cell. Running the cell
opens a file-upload dialog.

Accepted formats:

- `.npy`;
- `.npz` containing `cov_mask` or exactly one array;
- comma-delimited `.csv`;
- whitespace-delimited `.txt`.

For a model input with total concatenated length `N`, the mask must:

- have shape `N × N`;
- be finite;
- be binary;
- be symmetric.

Mask values have the following semantics:

- `1`: retain the standard sequence-paired covariance operation;
- `0`: suppress it by using independently averaged outer products.

The notebook prints the required shape after preparing the model input. It
saves:

- `<jobname>/cov_mask.npy`;
- `<jobname>/cov_mask_metadata.json`.

The metadata contains the original upload filename, shape, masked fraction,
query-bias setting, mask semantics, and SHA-256 of the applied array.

If masking is disabled, any mask retained from an earlier execution of the
cell is removed.

## Colab link

Open the committed notebook in Colab:

<https://colab.research.google.com/github/zzhangzzhang/homo-oligomer-assembly-constraints/blob/main/workflows/core_figures/workflows/af2/notebooks/AF2_query_bias_covariance_masking.ipynb>

This is experimental intervention code, not a replacement for maintained
ColabFold structure-prediction notebooks.
