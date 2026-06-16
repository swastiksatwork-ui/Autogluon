##### &#x09;		        Autogluon\_Optimisation



While doing my current project using python which partly also involves ml and an ai model in it I came across the package name Autogluon. I tried to install it first then it breaked because of version issues and then i skipped it for the later part of the project. Now when i returned to that part, **Autogluon** seemed much more necessary not because of its size heaviness but because its components speaks volumes about how the data is analyzed due to the sheer data inputs in multiple modals than best accurate model is used for the output 

Autogluon consists mainly of 5 modules: **Tabular**, **Multimodal**, **EDA**, **Timeseries**, **Core** while later could be added when deemed appropriate.



Now the interesting part is after configuring a venv(virtual environment) and understanding the needs of autogluon i installed many previous versions of python due to the terminal error of its saying lacking quite many version. And installing some other algo models in it as i deemed appropriate. After which is I was hit with a path error and then I need to fix it in a different not the usual path/to/file way. On the first run it took enormous amount of time notably more than half an hour and i was just about to quit the process but I left the laptop as it is later to find 10 models and it took enormous amount of time.Then later I found out that that autogluon also has packages ranging from {**extreme**}(need **gpu** and **cuda** core extra + some other things installed), **best\_v150** (the best after extreme which u can get just tweaking the preset then it was **5x** faster than bethe best model) {**best**} - used for benchmarks and competition, the **high\_v150**(  5x more faster than high) {**high**} - strong accuracy with faster inference speed, {**good**} - good accuracy with very fast inference speed and then **medium** which is the fastest but maybe much low on accuracy, but is said ideal for initial prototyping. Initially i though the equation is use high or good or medium model and the time complexity goes down and speed becomes enough fast. But later I find out there wasn't much of a difference in the speed even when I changed model yeah slight difference was there and maybe a quite in accuracy but nothing i deemed fast enough for my project. After my deep inspection in the terminal I came upon an interesting observation, the model spending most of time during that stage was **Catboost** which is one of the Custom models I installed, I had to think of how to reduce the time complexity without sac-ing accuracy. One obvious way is to disable **Catboost** and bade it a goodbye. Another way is separately using catboost by writing a .py script and separately using it. 



One another way was to reduce the number of folds at present what autogluon does by default in many of it high end presets (extreme, best\_v150, best, high, high\_v150, good, medium) is that It uses the concept of child models (S1- S8, by default) with something known as the **SequentialLocalFoldFittingStrategy** - which basically is is an internal fitting strategy used by AutoGluon Tabular when training models with cross‑validation folds one after another (sequentially) instead of in parallel. It has quite of a benefits such as much lower memory consumption compared to parallel fold fitting, slower overall training, but stable in environments where parallel training causes conflicts (e.g., Ray clusters, limited RAM, Jupyter, Colab). 



So to cut to chase what basically and this is the part where ppl get it wrong that so i would like to emphasis that happening is suppose u give a .csv file in autogluon.tabular\[catboost] for training and lets say it has 5 folds so it makes 5 models internally and it chunks the data in 5 parts for **"validation"** and **training**. Ideally A **fold** is used for validation once and training four times (in a 5-fold setup). That means if that csv file has suppose 1000 columns-> auto gluon makes 5  chunks of 1000 rows x 100 columns and 5 folds then each child model trains on roughly 80% of the rows and validates on 20% of the rows.

The model still sees all 100 columns..



So 5 training-validation cycles

≈ 5 × (1000 rows × 100 columns)



because each cycle uses the entire dataset, just with different train/validation splits. So that thing exactly could be fine\_tuned by increasing or decreasing the no. of folds and it has the most affect on time complexity as per my understanding.



This is were it got more interesting because right when I was digging deep across I came across something I didn't know previously, that is **Hyperparameters**





The definition goes ->  In machine learning, hyperparameters are **configuration settings** used to define the structure and behavior of a model. They are distinct from model parameters, which are learned from the training data. Hyperparameters are set before the training process begins and can significantly impact the performance and efficiency of the model.



Common examples:



Learning Rate: Controls how much to change the model in response to the estimated error each time the model weights are updated.



Batch Size: The number of training examples utilized in one iteration.



Number of Epochs: The number of complete passes through the training dataset.



Regularization Parameters: Such as L1 or L2 regularization, which help prevent overfitting.







So that takes me to a situation where I can manually fine-tune the training process not using the internal parameters but the external parameters(hyperparameters) to configure  directly how the machine interact with data which is very different internal parameter (weights, coefficient) and its made so to avoid the loss of function. After discovering hyper parameters  now the task is how do we know the explicit hyperparameters of a model. To extract that I made a .py file that would exactly do that inspect the model for its explicit hyperparameters. Interesting for catboost I came across this depth and iterations parameters which might be different than the common ones u see above in the examples. 



Now after going through this much of technicality I considered using a combined approached fine tune two things to the most time consuming model 

**No. of folds and** 

**No. of hyper parameters corresponding to the specific model** 



After hours of fine tuning catboost now I discovered the other algo package Neural\_Net\_Torch became the second highest consumer of time after that. This is when i discovered the other hyperparameters from the other model  such as Learning Rate, Batch Size, Number of epoch being the most contributer to the time complexity here. Again hours of tweaking with that that. 



The result was a model which initially tool more than **half and hour** to execute came down to 



**20 mins then to 10 mins -> 226 sec -> 170 sec -> 109 sec -> 67 sec -> 26 sec(now solely most consumer was NN\_torch) -> 24 sec-> 25 sec -> 11 sec -> 10 sec -> 5 sec -> currently 3 sec** (with 0 fold and maintaining the near-perfect accuracy). I would like to share my custom template for anyone using autogluon in future.



The biggest milestone was training many modal on multiple supervised algorithms and then also reducing time complexity roughly with the near perfect accuracy.



For anyone using autogluon i woulf like to share my fine tuned configuration setting which can reduce time complexity drastically



predictor.fit(

&#x20;   df,

&#x20;   hyperparameters ={

&#x20;       "RF": {},

&#x20;       "XT": {},

&#x20;       "GBM": {},

&#x20;       "XGB": {},

&#x20;       "NN\_TORCH": {

&#x20;           "num\_epochs": 15,

&#x20;           "hidden\_size": 79,

&#x20;           "num\_layers": 2, 

&#x20;           "learning\_rate": 0.005,

&#x20;           "max\_batch\_size": 1024

&#x20;       },

&#x20;       "CAT" :{

&#x20;           "depth": 4,

&#x20;           "iterations":44

&#x20;       }

&#x20;   },



&#x20;   presets = "best\_v150",

&#x20;   num\_bag\_folds = 0

)

