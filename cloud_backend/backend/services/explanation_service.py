from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import io
import joblib
import numpy as np
from PIL import Image, ImageOps
import librosa
import soundfile as sf
from .feature_service import extract_image_features, extract_audio_features
from .advanced_feature_service import extract_advanced_features

ROOT = Path(__file__).resolve().parents[2]


def explain_prediction(file_path, modality, prediction):
    version = prediction['model_version']
    folder = ROOT / 'backend/storage/models'
    if version == '2.0':
        folder = folder / 'v2'
    model = joblib.load(folder / f'{modality}_model.joblib')
    target = prediction['candidate_species']
    index = list(model.classes_).index(target)
    def score(path):
        if version == '2.0':
            features = extract_advanced_features(path, modality)
        else:
            features = (extract_image_features if modality == 'image' else extract_audio_features)(path)
        return float(model.predict_proba(features.reshape(1, -1))[0, index])
    baseline = score(file_path)
    regions = []
    heatmap = None
    with TemporaryDirectory() as directory:
        if modality == 'image':
            with Image.open(file_path) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((640, 640))
            # Compare against the same resized, losslessly saved image.
            path = Path(directory) / 'masked.png'
            image.save(path)
            baseline = score(path)
            w, h = image.size
            overlay = np.zeros((h, w, 4), dtype=np.uint8)
            for row in range(3):
                for col in range(3):
                    x0, x1 = col*w//3, (col+1)*w//3
                    y0, y1 = row*h//3, (row+1)*h//3
                    masked = image.copy()
                    masked.paste((128,128,128), (x0,y0,x1,y1))
                    masked.save(path)
                    delta = baseline - score(path)
                    regions.append({'row': row, 'column': col, 'confidence_drop': round(delta, 5)})
            scale = max([abs(r['confidence_drop']) for r in regions] + [1e-8])
            for r in regions:
                row,col = r['row'],r['column']
                d = r['confidence_drop']
                overlay[row*h//3:(row+1)*h//3,col*w//3:(col+1)*w//3] = (255,70,20,int(180*max(d,0)/scale))
            output = Image.alpha_composite(image.convert('RGBA'), Image.fromarray(overlay))
            buf = io.BytesIO(); output.save(buf, format='PNG')
            heatmap = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
        else:
            y, sr = librosa.load(file_path, sr=22050, mono=True, duration=10)
            path = Path(directory) / 'masked.wav'
            sf.write(path, y, sr, subtype='FLOAT')
            baseline = score(path)
            for i, indices in enumerate(np.array_split(np.arange(len(y)), 5)):
                if not len(indices): continue
                masked = y.copy(); masked[indices] = 0
                sf.write(path, masked, sr, subtype='FLOAT')
                regions.append({'start_seconds': round(int(indices[0])/sr,3), 'end_seconds': round((int(indices[-1])+1)/sr,3), 'confidence_drop': round(baseline-score(path),5)})
    estimator = model.steps[-1][1] if hasattr(model,'steps') else model
    weights = getattr(estimator,'feature_importances_',None)
    importance_type = 'global_tree_importance'
    if weights is None and hasattr(estimator,'coef_'):
        coef = np.asarray(estimator.coef_)
        weights = np.abs(coef[index] if len(coef)>1 else coef[0]); importance_type = 'absolute_class_coefficient'
    features = [] if weights is None else [{'feature_index':int(i),'importance':float(weights[i])} for i in np.argsort(weights)[-10:][::-1]]
    return {'method':'occlusion sensitivity','target_class':target,'baseline_confidence':baseline,'regions':regions,'heatmap':heatmap,'feature_importance':features,'importance_type':importance_type if features else None,'decision':{'status':prediction['status'],'confidence':prediction['confidence'],'threshold':prediction['threshold'],'margin':prediction['confidence_margin'],'margin_threshold':prediction.get('margin_threshold',0.1)},'limitations':'Perturbation sensitivity is not causal proof or species confirmation. Positive drops indicate support for the candidate. Image colors are relative within this observation.'}
