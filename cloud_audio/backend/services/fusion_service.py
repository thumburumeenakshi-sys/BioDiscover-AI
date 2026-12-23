from pathlib import Path
import csv
import math

ROOT = Path(__file__).resolve().parents[2]
METADATA = ROOT / 'datasets/processed/cleaned_ecological_metadata.csv'


def ecological_evidence(species, context):
    context = context or {}
    context = {k: v for k, v in context.items() if v is not None and v != ''}
    result = {'context': context, 'status': 'not_requested', 'reference_records': 0,
              'matching_records': {}, 'limitation': 'Occurrence records are presence-only and sampling-biased; absence of records is not evidence of absence.'}
    if not context:
        return result
    if not species:
        result['status'] = 'identity_unresolved'
        return result
    if not METADATA.is_file():
        result['status'] = 'reference_unavailable'
        return result
    with METADATA.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r.get('species','').casefold() == species.casefold()]
    result['reference_records'] = len(rows)
    matches = result['matching_records']
    for key in ('state', 'habitat', 'season'):
        if key in context:
            matches[key] = sum(r.get(key,'').strip().casefold() == str(context[key]).strip().casefold() for r in rows)
    if 'latitude' in context and 'longitude' in context:
        def nearby(r):
            try:
                a,b,c,d = map(math.radians, [float(context['latitude']),float(context['longitude']),float(r['latitude']),float(r['longitude'])])
                h = math.sin((c-a)/2)**2 + math.cos(a)*math.cos(c)*math.sin((d-b)/2)**2
                return 6371*2*math.asin(math.sqrt(min(1,max(0,h)))) <= 50
            except (ValueError, TypeError, KeyError):
                return False
        matches['within_50_km'] = sum(nearby(r) for r in rows)
    result['status'] = ('context_supported' if matches and all(matches.values()) else 'limited_context_support' if any(matches.values()) else 'insufficient_reference_evidence')
    result['matching_counts_are_independent'] = True
    return result


def fuse_predictions(image=None, audio=None, context=None):
    evidence = {k:v for k,v in [('image',image),('audio',audio)] if v is not None}
    if not evidence:
        raise ValueError('At least one modality is required')

    def response(status, prediction, confidence, explanation):
        ecology = ecological_evidence(prediction if status == 'known_species' else None, context)
        review = status != 'known_species' or any(v.get('review_required',False) for v in evidence.values())
        if ecology['status'] not in ('not_requested','context_supported'):
            review = True
        if ecology['status'] != 'not_requested':
            explanation += ' Ecological reference status: ' + ecology['status'].replace('_',' ') + '. Occurrence evidence does not establish identity or absence.'
        return {'success':True,'algorithm':'Confidence-aware decision fusion', 'modalities_used':list(evidence), 'fusion_mode':'multimodal' if len(evidence)==2 else 'single_modality', 'status':status,'prediction':prediction,'confidence':confidence,'explanation':explanation,'review_required':review,'evidence':evidence,'ecological_context':ecology,'investigation_priority':'high' if status in ('unknown_candidate','ambiguous') else 'medium' if review else 'low','confidence_note':'Model score or mean of model scores, not calibrated joint probability.'}

    if len(evidence)==1:
        name,r = next(iter(evidence.items()))
        return response(r['status'],r['prediction'],r['confidence'],f'Only {name} evidence is available. Cross-modal confirmation is unavailable.')
    i,a = image['status'],audio['status']
    x,y = image.get('candidate_species'),audio.get('candidate_species')
    if i == a == 'known_species':
        if x==y:
            return response('known_species',x,round((float(image['confidence'])+float(audio['confidence']))/2,4),'Visual and acoustic models agree on the same species.')
        return response('ambiguous','Conflicting species evidence',None,f'Image suggests {x}, while audio suggests {y}. Scientific review is required.')
    if a=='environmental_noise':
        return response(i,image['prediction'],image['confidence'],'Environmental audio noise was excluded. Decision is based on visual evidence only.')
    if i==a=='unknown_candidate':
        return response('unknown_candidate','Unfamiliar multimodal biological pattern',None,'Neither modality provides reliable known species recognition. Further investigation is required.')
    return response('ambiguous','Insufficient or inconsistent evidence',None,'The modalities do not provide consistent recognition. No species identity is forced.')
