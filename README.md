# COVID-19 Sentiment Analysis

مشروع تحليل مشاعر تغريدات COVID-19 باستخدام Simple RNN وLSTM وDistilBERT، مع تطبيق Streamlit، وفق متطلبات التكليف.

## 1. الملفات المطلوبة للبيانات

ضعي ملفي البيانات التاليين داخل المجلد الرئيسي للمشروع بجانب `sentiment_analysis.ipynb`:

- `Corona_NLP_train.csv`
- `Corona_NLP_test.csv` (اختياري)

ملفات البيانات غير مرفقة في هذه الحزمة.

## 2. تجهيز البيئة على Windows باستخدام CMD

أنشئي بيئة افتراضية:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. تشغيل التدريب

افتحي `sentiment_analysis.ipynb` في Jupyter Notebook أو VS Code، اختاري Kernel الخاص بالبيئة `.venv`، ثم شغّلي الخلايا بالترتيب. سيقوم Notebook بتدريب النماذج وحفظ ملفاتها داخل `saved_models`.

قد يحتاج تنزيل نموذج DistilBERT وبيانات NLTK إلى اتصال بالإنترنت.

## 4. تشغيل تطبيق Streamlit

بعد إكمال التدريب وإنشاء ملفات النماذج:

```cmd
streamlit run app.py
```

لا يمكن تشغيل التنبؤ قبل إنشاء ملفات النماذج المحفوظة من Notebook.
