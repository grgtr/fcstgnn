"""Recalculate tables and plots solely from committed results and prediction files."""
import settings
from diagnostics import diagnostics
from settings import CONFIG
import json,csv,shutil
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix,accuracy_score
import matplotlib.pyplot as plt
from datetime import datetime
from zoneinfo import ZoneInfo
OUT=Path("reports")
OUT.mkdir(exist_ok=True)
REF=json.loads(Path("configs/reference.json").read_text())
NAMES={"HAR":"UCI-HAR","ISRUC":"ISRUC-S3"}
METRICS={"rmse":"RMSE ↓","score":"Score ↓","accuracy":"Accuracy, % ↑","macro_f1":"Macro-F1, % ↑"}
def load(path): return path.read_text() and json.loads(path.read_text())
def stats(values):
    return f"{np.mean(values):.2f} ± {np.std(values,ddof=1):.2f}" if len(values)>1 else f"{values[0]:.2f}"
def check_predictions(directory,record,rul):
    with np.load(directory/("epoch-%s.npz"%record["epoch"])) as f:
        y,p=f["y"],f["p"]
    if rul:
        d=p.astype(float)-y
        m={"rmse":np.linalg.norm(d)/np.sqrt(len(d)),"score":sum(np.exp(abs(x)/(10 if x>=0 else 13))-1 for x in d)}
    else:
        cm=confusion_matrix(y,p)
        m={"accuracy":accuracy_score(y,p)*100,"macro_f1":100*np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)))}
    for key,v in m.items(): np.testing.assert_allclose(record[key],v,rtol=1e-6)
    return y,p
def saveplot(fig,name):
    fig.tight_layout()
    fig.savefig(OUT/name,dpi=150,bbox_inches="tight")
    plt.close(fig)
def charts(data):
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"font.size":9})
    for key,title,file in [("loss","Среднее значение функции потерь по батчам","loss.png"),("validation","Валидация · сумма MSE по батчам для RUL, Accuracy (%) для классификации","validation.png")]:
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        for ax,(name,jobs) in zip(axes.flat,data.items()):
            arr=np.array([[h[key] for h in run["history"]] for run in jobs])
            if not len(arr):
                ax.set_visible(False)
                continue
            t=np.arange(1,arr.shape[1]+1)
            for x in arr: ax.plot(t,x,color="#88b8ca",alpha=.45,lw=.8)
            ax.plot(t,arr.mean(0),color="#074b65",lw=1.6)
            ax.set_title(NAMES.get(name,name))
            ax.set_xlabel("Эпоха")
            if key=="loss" and arr.min()>0: ax.set_yscale("log")
            ax.grid(alpha=.2)
        fig.suptitle(title)
        saveplot(fig,file)
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for ax,name in zip(axes.flat,list(REF)[:4]):
        jobs=data[name]
        if not jobs:
            ax.set_visible(False)
            continue
        d=np.concatenate([j["p"]-j["y"] for j in jobs])
        ax.hist(d,bins=32,color="#277a90")
        ax.axvline(0,color="#b04b21",ls="--")
        ax.set_title(f"{name} · средняя ошибка {d.mean():+.2f}")
        ax.set_xlabel("Прогноз минус истинный RUL, циклы")
        ax.set_ylabel("Число прогнозов")
    fig.suptitle("Распределение ошибок на тесте по всем запускам")
    saveplot(fig,"rul.png")
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for ax,name,labels in zip(axes,["HAR","ISRUC"],[["Walk","Up","Down","Sit","Stand","Lay"],["Wake","N1","N2","N3","REM"]]):
        if not data[name]:
            ax.set_visible(False)
            continue
        cm=sum(confusion_matrix(j["y"],j["p"],labels=range(len(labels))) for j in data[name])
        a=100*cm/cm.sum(1,keepdims=True)
        ax.imshow(a,cmap="Blues",vmin=0,vmax=100)
        for (i,k),v in np.ndenumerate(a):
            ax.text(k,i,f"{v:.1f}",ha="center",va="center",color="white" if v>55 else "#102234")
        ax.set_xticks(range(len(labels)),labels)
        ax.set_yticks(range(len(labels)),labels)
        ax.set_title(NAMES[name])
        ax.set_xlabel("Прогноз")
        ax.set_ylabel("Истинный класс")
    fig.suptitle("Матрицы ошибок · доля внутри истинного класса, %")
    saveplot(fig,"confusion.png")

def main():
    state=load(Path("runs/queue.json")) if Path("runs/queue.json").exists() else {}
    data={name:[] for name in REF}
    flat=[]
    for path in sorted(Path("runs").glob("*/*/result.json")):
        d=path.parent
        j=load(path)
        name=j["name"]
        rul=name.startswith("FD")
        history=load(d/"epochs.json")
        assert len(history)==CONFIG[name]["epoch"]==j["epochs"]
        vetted=[h for h in history if "test" in h]
        pick=min(vetted,key=lambda r:r["test"]["rmse"]) if rul else vetted[-1]
        assert pick["epoch"]==j["github"]["epoch"]
        assert vetted[-1]["epoch"]==j["validation_only"]["epoch"]
        for key in ["validation_only","github"]:
            j["y"],j["p"]=check_predictions(d,j[key],rul)
            flat.append(dict(dataset=name,seed=j["seed"],selection=key,seconds=j["seconds"],**j[key]))
        j["history"]=history
        j["config"]=load(d/"config.json")
        data[name].append(j)
    if not flat: raise SystemExit("Нет завершённых запусков")
    with (OUT/"metrics.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=["dataset","seed","selection","epoch","validation",*METRICS,"seconds"])
        writer.writeheader()
        writer.writerows(flat)
    charts(data)
    njobs=len(flat)//2
    total=sum(v["seconds"] for v in state.get("jobs",{}).values())
    text=["# FC-STGNN · воспроизведение результатов", "",
          f"Срез на {datetime.now(ZoneInfo('Europe/Moscow')):%d.%m.%Y %H:%M} МСК. Завершено **{njobs} из {len(REF)*state.get('target',10)}** обучений. Время процессов обучения на RTX 5070 Ti с запуском Python, валидацией и сохранением весов составило **{total/3600:.3f} GPU-ч**. Загрузка и предобработка исключены.",
          "", "## Сопоставление с таблицами 1–3", "",
          "Основной протокол соответствует [коду авторов](https://github.com/Frank-Wang-oss/FCSTGNN/tree/93f2387feff4457b17016b33931a7dc6ec757719). Эталон взят из [статьи v3](../2309.05305v3.pdf). Указаны среднее и выборочное стандартное отклонение по seed. При одном запуске приведено только значение. Для расчёта Δ из среднего результата воспроизведения вычтено значение из статьи. Для классификации разность указана в процентных пунктах. Последний столбец показывает относительное изменение.",
          "", "|Набор|Метрика|n|Статья|Эксперимент|Δ|Δ, %|","|---|---|---:|---:|---:|---:|---:|"]
    differences=[]
    for name,jobs in data.items():
        if not jobs: continue
        for key,(target,sigma) in REF[name].items():
            values=[j["github"][key] for j in jobs]
            diff=np.mean(values)-target
            differences.append((abs(diff)/target,name,key,diff))
            text.append(f"|{NAMES.get(name,name)}|{METRICS[key]}|{len(values)}|{target:.2f} ± {sigma:.2f}|{stats(values)}|{diff:+.2f}|{100*diff/target:+.2f}|")
    _,name,key,diff=max(differences)
    text+=["",f"Наибольшее относительное расхождение у {NAMES.get(name,name)} по {METRICS[key]} ({100*diff/REF[name][key][0]:+.2f}%). В [CSV](metrics.csv) приведены отдельные запуски и номера выбранных эпох.",
           "","## Влияние выбора по тесту", "",
           "Код RUL при каждом улучшении валидации проверяет тест и затем выбирает минимум тестового RMSE среди этих кандидатов. Это оптимистичная оценка. Контрольный вариант берёт последнее строгое улучшение валидации и не использует тест для выбора. Score относится к той же эпохе, что RMSE.",
           "","|Набор|GitHub RMSE|Только валидация RMSE|GitHub Score|Только валидация Score|Разные эпохи|","|---|---:|---:|---:|---:|---:|"]
    for name,jobs in data.items():
        if not name.startswith("FD") or not jobs: continue
        values=[stats([j[sel][m] for j in jobs]) for m in ["rmse","score"] for sel in ["github","validation_only"]]
        diff=sum(j["github"]["epoch"]!=j["validation_only"]["epoch"] for j in jobs)
        text.append(f"|{name}|"+"|".join(values)+f"|{diff}/{len(jobs)}|")
    text+=diagnostics(data,REF)
    text+=["","## Условия и ограничения", "",
           "- Взяты исходные классы FC-STGNN с 1D-CNN, позиционным кодированием и двумя ветвями графовой свёртки. Размер окна 2, шаги 1 и 2, усреднение по времени. Adam, lr 0,001, batch 100, FP32. Обучение длится 41 эпоху по коду, в тексте статьи указано 40.",
           "- C-MAPSS использует 14 сенсоров и ограничение RUL в 125 циклов. Нормализация по режимам обучена до деления обучающих окон 80/20. Перекрывающиеся окна одного двигателя могут попасть в обе части. Тестовые двигатели отделены. RMSE измеряется в циклах. Для ошибки d = прогноз − факт каждый вклад в Score равен exp(−d/13) − 1 при d < 0 и exp(d/10) − 1 иначе.",
           "- В UCI-HAR сохранён официальный тест, 20% обучающей части отданы на валидацию при random_state=42. Статья описывает случайные 60/20/20. Для ISRUC-S3 разделение 60/20/20 проводится внутри каждого участника. Полученные оценки сна не измеряют перенос на новых участников.",
           "- Для классификации выбрана первая эпоха с максимальной точностью на валидации. По её тестовым предсказаниям рассчитан Macro-F1. Файлы авторов сохраняют историю улучшений без итогового расчёта Macro-F1.",
           "- Seed задаёт инициализацию и, для RUL и ISRUC, разбиение. Разброс включает оба источника. [Исходные seed неизвестны](https://github.com/Frank-Wang-oss/FCSTGNN/issues/12#issuecomment-2249279435). Использован PyTorch 2.11.0+cu128 из-за совместимости Blackwell. Побитовое совпадение между системами не гарантировано.",
           "- При прямом создании моделей из GitHub получены 19 921 параметр FD001 и 51 805 ISRUC. В таблице 6 указаны 20 225 и 51 822. Возможны отличия опубликованных конфигураций от исследовательских. Приведённые различия протокола не доказывают причину конкретного отклонения метрик.",
           "", "## Ресурсы и состав выборок", "",
           "|Набор|Train / Val / Test|Параметры|Среднее время обучения, с|Пик тензоров CUDA, МиБ|Пик RSS по эпохам, МиБ|","|---|---|---:|---:|---:|---:|"]
    for name,jobs in data.items():
        if not jobs: continue
        cfg=jobs[0]["config"]
        sizes=" / ".join(map(str,cfg["data"]["split"]))
        text.append(f"|{NAMES.get(name,name)}|{sizes}|{cfg['trainable']}|{np.mean([j['seconds'] for j in jobs]):.1f}|{max(j['peak_cuda_mib'] for j in jobs):.0f}|{max(h['rss_mib'] for j in jobs for h in j['history']):.0f}|")
    sizes={folder:sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file())/2**30 for folder in ["data","runs",".venv"]}
    text+=["",f"Логический объём данных {sizes['data']:.2f} ГиБ, запусков {sizes['runs']:.2f} ГиБ, окружения {sizes['.venv']:.2f} ГиБ. Общие файлы кеша uv могут занимать меньше физического места. Свободно в WSL {shutil.disk_usage('.').free/2**30:.1f} ГиБ.",
           "","## Диагностика","","Тонкие линии соответствуют отдельным запускам, тёмная линия показывает среднее. На графике функции потерь шкала логарифмическая. Повторные прогнозы одного объекта в разных запусках не являются независимыми наблюдениями.",
           "","![Обучение](loss.png)","","![Валидация](validation.png)","","![Ошибки RUL](rul.png)","","![Классификация](confusion.png)","","[Журнал](../JOURNAL.md) · [Инструкции](../README.md) · [Конфигурации](../configs/models.json)"]
    tmp=OUT/"report.tmp"
    tmp.write_text("\n".join(text)+"\n")
    tmp.replace(OUT/"REPRODUCTION.md")
    print("Validated",njobs,"runs",flush=True)

if __name__=="__main__": main()
