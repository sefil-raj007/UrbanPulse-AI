import json
from pathlib import Path
from urbanpulse import train_models, fleet_snapshot, analyze

if __name__=='__main__':
    models,metrics=train_models()
    print(json.dumps(metrics,indent=2))
    folder=Path(__file__).resolve().parent/'data'; folder.mkdir(exist_ok=True)
    analyze(fleet_snapshot(),models).to_csv(folder/'sample_fleet.csv',index=False)
    (folder/'evaluation.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
