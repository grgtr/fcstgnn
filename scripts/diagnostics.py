"""Descriptive post-hoc diagnostics, no epoch selection or parameter changes."""
import numpy as np
from sklearn.metrics import confusion_matrix

def diagnostics(data,reference):
    text=["","## Где расходятся результаты",""]
    for name,title,labels in [
        ("HAR","UCI-HAR",["ходьба","подъём по лестнице","спуск по лестнице","сидя","стоя","лёжа"]),
        ("ISRUC","ISRUC-S3",["бодрствование","N1","N2","N3","REM"])]:
        jobs=data[name]
        if not jobs: continue
        a=np.array([j["github"]["accuracy"] for j in jobs])
        gap=a.mean()-reference[name]["accuracy"][0]
        cm=sum(confusion_matrix(j["y"],j["p"],labels=range(len(labels))) for j in jobs)
        freq=cm/cm.sum(1,keepdims=True)
        i=freq.diagonal().argmin()
        k=np.argmax(freq[i]*(np.arange(len(labels))!=i))
        text.append(f"- **{title}.** Отклонение средней точности от статьи {gap:+.2f} п.п., диапазон запусков {a.min():.2f}–{a.max():.2f}%. Самая низкая полнота у класса «{labels[i]}» ({freq[i,i]*100:.1f}%). В {freq[i,k]*100:.1f}% примеров этого класса модель предсказывала «{labels[k]}».")
    series=[j for name,jobs in data.items() if name.startswith("FD") for j in jobs]
    if series:
        a=np.array([j["github"]["epoch"] for j in series])
        b=np.array([j["validation_only"]["epoch"] for j in series])
        gain=np.array([j["validation_only"]["rmse"]-j["github"]["rmse"] for j in series])
        text+= [f"- **C-MAPSS.** В {sum(a!=b)} из {len(series)} обучений выбор эпохи по тесту изменил результат. При одинаковом весе каждого обучения это уменьшило публикуемый RMSE в среднем на {gain.mean():.2f} цикла. Медианные номера эпох составили {np.median(a):g} по тесту и {np.median(b):g} по валидации. Это эффект способа оценки при тех же обученных моделях.",
                "", "Экспоненциальный Score особенно чувствителен к крупным ошибкам и сильнее штрафует завышенный прогноз ресурса. Ниже доли вычислены отдельно в каждом запуске и затем усреднены. Для каждого тестового набора выбраны 5% двигателей с наибольшим вкладом в Score с округлением количества вверх.",
                "","|Набор|Средняя ошибка, циклы|Доля Score от завышений|Доля Score у худших 5%|","|---|---:|---:|---:|"]
        for name,jobs in data.items():
            if not name.startswith("FD") or not jobs: continue
            rows=[]
            for j in jobs:
                d=j["p"].astype(float)-j["y"]
                score=np.expm1(np.where(d<0,-d/13,d/10))
                worst=np.sort(score)[-int(np.ceil(len(d)*.05)):]
                rows.append([d.mean(),100*score[d>0].sum()/score.sum(),100*worst.sum()/score.sum()])
            m,p,w=np.mean(rows,axis=0)
            text.append(f"|{name}|{m:+.2f}|{p:.1f}%|{w:.1f}%|")
    return text
