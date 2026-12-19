# Data

This project uses the **Credit Card Fraud Detection** dataset published by the Machine
Learning Group of Université Libre de Bruxelles (ULB) and Worldline:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The CSV is **not committed** to this repository. It is 144 MB and the license (ODbL for the
database, DbCL for the contents) is best respected by pointing at the source rather than
redistributing it.

## Getting the file

Option 1, Kaggle CLI:

```bash
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip -d data/
```

Option 2, from the browser: open the dataset page, sign in, click **Download**, and move
`creditcard.csv` into this folder.

Option 3, on Kaggle or Colab: attach the dataset as an input. The notebooks look for
`/kaggle/input/creditcardfraud/creditcard.csv` automatically, so no download is needed.

## Expected file

`data/creditcard.csv` with 284,807 data rows and 31 columns: `Time`, `V1`–`V28`, `Amount`,
`Class`. The notebooks fail loudly with a clear message if the file is missing, and notebook
01 reports the row and fraud counts so a wrong or truncated file is obvious immediately.

A quick integrity check if you want one: the file should hash to
`sha256 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
