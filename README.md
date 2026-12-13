# Twitter Sentiment Analysis | تحليل التغريدات

Flags racist or sexist English tweets using TF-IDF and Logistic Regression, with a bilingual Streamlit demo.
The dataset labels abusive content, not positive vs negative mood.

## Results on unseen tweets (5,674)

| Metric | Value |
|---|---|
| Precision | 0.58 |
| Recall | 0.68 |
| F1 | 0.62 |
| Accuracy | 0.95 (flagging nothing: 0.93) |

Chosen by 5-fold cross-validation on F1, over Linear SVM and Complement Naive Bayes.

## What I handled
- Only about 7% of tweets are abusive, so models are compared on F1 and use balanced class weights where supported.
- 31,962 tweets become 28,366 after removing duplicates, so the same text is never in both train and test.
- Mentions and links are removed; hashtag words are kept.

## Run it
```bash
pip install -r requirements.txt
python -m src.train        # train and print metrics
streamlit run app.py       # demo
jupyter notebook notebooks/twitter_sentiment_analysis.ipynb
```

## Limitations
English only. About 4 in 10 flagged tweets are false alarms, and about 1 in 3 abusive tweets is missed. It reads words, not intent.

---

<div dir="rtl">

## بالعربي
مشروع بيكتشف التغريدات الإنجليزية العنصرية أو المتحيزة جنسيًا، ومعاه تطبيق Streamlit بالعربي والإنجليزي.

**النتايج على تغريدات جديدة:** الموديل بيلاقي حوالي 68% من المسيئة، ومن كل 10 تغريدات بيعلّم عليها حوالي 4 إنذارات غلط.

**أهم فكرة:** التغريدات المسيئة حوالي 7% بس، عشان كده الدقة (95%) لوحدها بتضلل، وبنقارن الموديلات بمقياس F1.

**القيود:** إنجليزي فقط، ومشروع تعليمي ما ينفعش يتاخد بيه قرار لوحده.

</div>
