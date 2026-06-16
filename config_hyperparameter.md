For anyone using AutoGluon, I would like to share the hyperparameter settings I used, this would reduce the time complexity drastically:

```python
predictor.fit(
    df,
    hyperparameters={
        "RF": {},
        "XT": {},
        "GBM": {},
        "XGB": {},
        "NN_TORCH": {
            "num_epochs": 15,
            "hidden_size": 79,
            "num_layers": 2,
            "learning_rate": 0.005,
            "max_batch_size": 1024
        },
        "CAT": {
            "depth": 4,
            "iterations": 44
        }
    },
    presets="best_v150",
    num_bag_folds=0
)
```
