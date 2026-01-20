import os
import pandas as pd
from dateutil.relativedelta import relativedelta
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import precision_recall_curve



def get_data(data_artifact_path, file_name):
    raw_prep_path = os.path.join(data_artifact_path, f"{file_name}_prep1.csv")
    if not os.path.isfile(raw_prep_path):
        events_df = pd.read_csv(os.path.join(data_artifact_path, f"{file_name}.csv"))
        events_df['datetime'] = pd.to_datetime(events_df['event_time'])
        events_df['date'] = events_df['datetime'].dt.date
        events_df['weekday'] = events_df['datetime'].dt.weekday
        events_df['hour'] = events_df['datetime'].dt.hour
        events_df.to_csv(raw_prep_path,index = False)
    events_df= pd.read_csv(raw_prep_path, parse_dates=['datetime','date'])
    return events_df


def evaluate(events_df, models, feature_extractors_conf, days_train, days_val, days_test, days_slide,
             limit_folds=0):
    print("creating the cross validation dates")
    cv = []
    train_start = events_df['date'].min()
    while True:
        train_end = train_start + relativedelta(days=days_train)
        validation_end = train_end + relativedelta(days=days_val)
        test_end = validation_end + relativedelta(days=days_test)
        if test_end < events_df['date'].max():
            cv.append(
                dict(train_start=train_start, train_end=train_end, validation_end=validation_end,
                     test_end=test_end))
            train_start = train_start + relativedelta(days=days_slide)
        else:
            break

    results = []
    batch_datasets = {}
    batch_models = {}
    if limit_folds > 0:
        cv = cv[:limit_folds]
    for cv_ in cv:
        batch = cv_['validation_end']
        print(f'batch test start at {cv_["validation_end"]}')
        train_df = events_df[(events_df['date'] > cv_['train_start']) & (events_df['date'] <= cv_['train_end'])]
        validation_df = events_df[(events_df['date'] > cv_['train_end']) & (events_df['date'] <= cv_['validation_end'])]
        test_df = events_df[(events_df['date'] > cv_['validation_end']) & (events_df['date'] <= cv_['test_end'])]

        for feature_extractor_name, feature_extractor_conf in feature_extractors_conf.items():

            print('extract features')
            feature_extractor = feature_extractor_conf["class"](**feature_extractor_conf["args"])
            feature_extractor.fit(train_df)
            train_features, train_y = feature_extractor.transform(train_df)
            val_features, val_y = feature_extractor.transform(validation_df)
            test_features, test_y = feature_extractor.transform(test_df)

            X_for_grid_cv = pd.concat([train_features, val_features]).reset_index(drop=True)
            y_for_grid_cv = pd.concat([train_y, val_y]).reset_index(drop=True)
            cv_for_grid_cv = [[list(range(0, train_y.shape[0])), list(range(train_y.shape[0], y_for_grid_cv.shape[0]))]]
            batch_datasets[str(batch)] = dict(test_df=test_df, test_features=test_features, test_y=test_y)
            batch_models[str(batch)] = dict()
            for model_name, model_params in models.items():
                print(f'fit {model_name}')
                clf_cv = GridSearchCV(model_params['class'](), model_params['args'], cv=cv_for_grid_cv)

                clf_cv.fit(X_for_grid_cv, y_for_grid_cv)
                preds_test = clf_cv.predict(test_features)
                probs_test = clf_cv.predict_proba(test_features)[:, 1]

                preds_val = clf_cv.predict(val_features)
                probs_val = clf_cv.predict_proba(val_features)[:, 1]

                precision, recall, thresholds = precision_recall_curve(val_y, probs_val)
                optimized_threshold = thresholds[(2 * (precision * recall) / (precision + recall)).argmax()]
                preds_optimized_test = [probs_test > optimized_threshold][0].astype(int)

                model_res = dict(batch=str(batch), model_name=model_name, best_params=clf_cv.best_params_,
                                 features=feature_extractor_name,
                                 accuracy_score=accuracy_score(test_y, preds_test),
                                 f1_score=f1_score(test_y, preds_test),
                                 precision=precision_score(test_y, preds_test),
                                 recall=recall_score(test_y, preds_test),
                                 f1_score_optimized=f1_score(test_y, preds_optimized_test),
                                 optimized_threshold=optimized_threshold)
                batch_models[str(batch)][model_name] = clf_cv
                results.append(model_res)
    return results, batch_datasets, batch_models


