"""Resume sentence-level stance scoring and export decision-level communications features."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parent
MODEL = 'thanatchon36/cbtone-fomc-roberta-repl'
REVISION = '321c130665abeea72b2cfa5479d3833dc982f580'
LABELS = ('dovish', 'neutral', 'hawkish')
COUNTS = ('statement_count', 'speech_count', 'comms_count')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', newline='', encoding='utf-8') as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_csv(path, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(path, write)


def validate_score(score):
    probs = [score['p_' + label] for label in LABELS]
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in probs) or abs(sum(probs) - 1) > 1e-5:
        raise ValueError('Invalid stance probabilities')
    if not math.isclose(score['net_hawkish'], score['p_hawkish'] - score['p_dovish'], abs_tol=1e-6):
        raise ValueError('Inconsistent net hawkishness')
    if score['sentences'] < 1 or score['windows'] < score['sentences']:
        raise ValueError('Invalid sentence/window counts')


def load_inputs(input_dir):
    base = read_csv(input_dir / 'composite_dataset.csv')
    lookup = {(r['date'], r['central_bank']): r for r in base}
    if not base or len(lookup) != len(base):
        raise ValueError('Missing or duplicate composite decision keys')
    previous = {}
    for bank in {r['central_bank'] for r in base}:
        dates = sorted(r['date'] for r in base if r['central_bank'] == bank)
        previous.update({(date, bank): dates[i-1] for i, date in enumerate(dates) if i})
    docs, seen = [], set()
    for bank, name in [('boc', 'BoC'), ('fed', 'Fed')]:
        filename = f'factor_communications_{bank}.csv'
        for row_number, row in enumerate(read_csv(input_dir / filename), start=2):
            key = row['decision_date'], row['central_bank']
            if key not in lookup or row['central_bank'] != name:
                raise ValueError(f'Invalid decision/bank in {filename}:{row_number}')
            if row['doc_type'] not in ('statement', 'speech') or not row['text'].strip():
                raise ValueError('Invalid document type or empty text')
            if row['doc_date'] >= row['decision_date'] or (key in previous and row['doc_date'] < previous[key]):
                raise ValueError('Document falls outside its prior-decision window')
            target = lookup[key]
            if row['target'] != target['target'] or any(float(row[k]) != float(target[k]) for k in ('target_id', 'rate_change_bps')):
                raise ValueError('Document target does not match composite target')
            text_sha = hashlib.sha256(row['text'].encode()).hexdigest()
            doc_id = digest([name, row['doc_date'], row['doc_type'], text_sha])
            assignment = (key, doc_id)
            if assignment in seen:
                raise ValueError('Duplicate document within a decision window')
            seen.add(assignment)
            docs.append({**row, 'doc_id': doc_id, 'text_sha256': text_sha,
                         'source_file': filename, 'source_row': row_number})
    grouped = {}
    for row in docs:
        key = row['decision_date'], row['central_bank']
        counts = grouped.setdefault(key, {'statement_count': 0, 'speech_count': 0, 'comms_count': 0})
        counts[row['doc_type'] + '_count'] += 1
        counts['comms_count'] += 1
    for key, row in lookup.items():
        for field in COUNTS:
            if int(row[field]) != grouped.get(key, {}).get(field, 0):
                raise ValueError(f'Communication count mismatch: {key}, {field}')
    return base, docs


class ScoreCache:
    def __init__(self, path, profile):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.run_id = digest(profile)
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (run_id TEXT, doc_id TEXT, result TEXT, PRIMARY KEY(run_id, doc_id))')
        self.db.commit()

    def get(self, doc_id):
        row = self.db.execute('SELECT result FROM scores WHERE run_id=? AND doc_id=?', (self.run_id, doc_id)).fetchone()
        if row is None:
            return None
        result = json.loads(row[0])
        validate_score(result)
        return result

    def put(self, doc_id, result):
        validate_score(result)
        with self.db:
            self.db.execute('INSERT INTO scores VALUES (?, ?, ?)', (self.run_id, doc_id, json.dumps(result)))

    def close(self):
        self.db.close()


class TextScorer:
    def __init__(self, profile, device, batch_size):
        os.environ.setdefault('HF_HOME', str(ROOT / 'data/raw/hf-cache'))
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
        import torch
        import pysbd
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        self.torch, self.batch_size = torch, batch_size
        self.device = ('mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device
        # The trial already downloaded this exact revision. No network or remote code is needed.
        model_dir = snapshot_download(profile['model'], revision=profile['revision'], local_files_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True
        ).to(self.device).eval()
        self.labels = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        if set(self.labels) != set(LABELS):
            raise ValueError(f'Unexpected labels: {self.labels}')
        self.segmenter = pysbd.Segmenter(language='en', clean=False)
        print(f'Model ready on {self.device}; label order: {self.labels}', flush=True)

    def __call__(self, text):
        torch = self.torch
        sentences = [s.strip() for s in self.segmenter.segment(text) if s.strip()]
        if not sentences:
            raise ValueError('No sentences found')
        enc = self.tokenizer(sentences, truncation=True, max_length=256, stride=0,
                             return_overflowing_tokens=True, padding=False)
        mapping = enc.pop('overflow_to_sample_mapping')
        sums = torch.zeros((len(sentences), 3))
        counts = torch.zeros(len(sentences))
        with torch.inference_mode():
            for start in range(0, len(mapping), self.batch_size):
                stop = min(start + self.batch_size, len(mapping))
                batch = self.tokenizer.pad(
                    [{k: v[i] for k, v in enc.items()} for i in range(start, stop)],
                    padding=True, return_tensors='pt')
                probs = self.model(**{k: v.to(self.device) for k, v in batch.items()}).logits.softmax(-1).cpu()
                for offset, index in enumerate(mapping[start:stop]):
                    sums[index] += probs[offset]
                    counts[index] += 1
        means = (sums / counts[:, None]).mean(0)
        result = {'p_' + label: means[i].item() for i, label in enumerate(self.labels)}
        result.update(sentences=len(sentences), windows=len(mapping),
                      net_hawkish=result['p_hawkish'] - result['p_dovish'])
        validate_score(result)
        return result


def aggregate(base, scored):
    groups = {}
    for row in scored:
        groups.setdefault((row['decision_date'], row['central_bank'], row['doc_type']), []).append(row)
    features = []
    for row in base:
        date, bank = row['date'], row['central_bank']
        statements = groups.get((date, bank, 'statement'), [])
        speeches = groups.get((date, bank, 'speech'), [])
        feature = {'date': date, 'central_bank': bank,
                   'statement_count': len(statements), 'speech_count': len(speeches),
                   'comms_count': len(statements) + len(speeches), 'has_speeches': int(bool(speeches))}
        for name in COUNTS:
            if feature[name] != int(row[name]):
                raise ValueError('Cannot aggregate incomplete document scores')
        for label in LABELS:
            feature['stmt_p_' + label] = statistics.fmean(d['p_' + label] for d in statements) if statements else None
        feature['stmt_net_hawkish'] = statistics.fmean(d['net_hawkish'] for d in statements) if statements else None
        for label in LABELS:
            feature['speech_p_' + label + '_mean'] = statistics.fmean(d['p_' + label] for d in speeches) if speeches else None
        nets = [d['net_hawkish'] for d in speeches]
        feature['speech_net_hawkish_mean'] = statistics.fmean(nets) if nets else None
        feature['speech_net_hawkish_max'] = max(nets) if nets else None
        feature['speech_net_hawkish_std'] = statistics.pstdev(nets) if nets else None
        features.append(feature)
    return features


def run(args, scorer_factory=TextScorer, profile=None):
    base, docs = load_inputs(args.input_dir)
    profile = profile or {
        'model': MODEL, 'revision': REVISION, 'algorithm': 'sentence-mean-v1',
        'max_tokens': 256, 'stride': 0, 'dtype': 'float32',
        'packages': {name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'tokenizers', 'pysbd')},
    }
    cache = ScoreCache(args.cache, profile)
    started = perf_counter()
    try:
        scores = {r['doc_id']: cache.get(r['doc_id']) for r in docs}
        pending = [r for r in docs if scores[r['doc_id']] is None]
        print(f'{len(docs)} input documents; {len(docs)-len(pending)} cached; {len(pending)} pending', flush=True)
        if args.aggregate_only and pending:
            raise ValueError('Aggregation refused: scoring is incomplete')
        scorer = scorer_factory(profile, args.device, args.batch_size) if pending and not args.aggregate_only else None
        new_count, scored_words = 0, 0
        total_words = sum(len(r['text'].split()) for r in pending)
        scoring_start = perf_counter()
        for row in pending:
            if args.limit is not None and new_count >= args.limit:
                break
            if scores[row['doc_id']] is not None:
                continue
            tick = perf_counter()
            result = scorer(row['text'])
            result['seconds'] = perf_counter() - tick
            cache.put(row['doc_id'], result)
            scores[row['doc_id']] = result
            new_count += 1
            scored_words += len(row['text'].split())
            if new_count == 1 or new_count % 25 == 0 or new_count == len(pending):
                elapsed = perf_counter() - scoring_start
                eta = elapsed * max(0, total_words - scored_words) / max(1, scored_words) / 60
                print(f'{len(docs)-len(pending)+new_count}/{len(docs)} saved; elapsed {elapsed/60:.1f} min; estimated remaining {eta:.1f} min', flush=True)
        missing = sum(scores[r['doc_id']] is None for r in docs)
        if missing:
            print(f'Checkpoint saved; {missing} documents remain. Final CSVs were not written.', flush=True)
            return {'complete': False, 'newly_scored': new_count, 'remaining': missing}
        scored = []
        for row in docs:
            # Outcome labels and raw text are deliberately excluded from the feature export.
            score = {k: row[k] for k in ('doc_id', 'source_file', 'source_row', 'decision_date',
                     'central_bank', 'doc_date', 'doc_type', 'text_sha256')}
            score.update(scores[row['doc_id']])
            scored.append(score)
        features = aggregate(base, scored)
        write_csv(args.output_dir / 'communication_scores.csv', scored)
        write_csv(args.output_dir / 'communication_features.csv', features)
        inputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            args.input_dir / 'composite_dataset.csv', args.input_dir / 'factor_communications_boc.csv',
            args.input_dir / 'factor_communications_fed.csv']}
        manifest = {'complete': True, 'profile': profile, 'cache_profile_id': cache.run_id,
                    'input_sha256': inputs, 'documents': len(scored), 'decisions': len(features),
                    'no_speech_decisions': sum(not r['has_speeches'] for r in features),
                    'newly_scored_this_run': new_count, 'run_seconds': perf_counter() - started,
                    'total_document_scoring_seconds': sum(r['seconds'] for r in scored),
                    'aggregation': 'Equal chunks per sentence; equal sentences per document; equal documents per type/decision. Speech std uses population standard deviation.',
                    'missing_values': 'Blank speech stance fields denote no speeches; do not interpret as neutral.'}
        atomic_write(args.output_dir / 'communication_features_manifest.json', lambda f: json.dump(manifest, f, indent=2))
        print(f"COMPLETE: {len(scored)} document scores and {len(features)} decision features in {args.output_dir}", flush=True)
        return manifest
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/processed')
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/raw/comms_scoring.sqlite')
    parser.add_argument('--device', choices=['auto', 'mps', 'cpu'], default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--limit', type=int, help='Score at most this many uncached documents, then stop safely')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 0):
        parser.error('batch-size must be positive and limit nonnegative')
    run(args)


if __name__ == '__main__':
    main()
