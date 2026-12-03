"""Durable, fail-closed accounting. No credentials, prompts or responses stored."""
import hashlib
import json
import sqlite3
import os
from contextlib import contextmanager
from decimal import Decimal, localcontext
from pathlib import Path


class BudgetError(RuntimeError):
    stage = 'budget_enforcement'

    def __init__(self):
        super().__init__('OpenRouter monetary safety check failed; no automatic retry')


class BudgetExhausted(BudgetError):
    """Verified affordable balance is insufficient; no reservation or dispatch occurred."""
    stage = "budget_exhausted"


def amount(value):
    if isinstance(value, bool) or value is None:
        raise BudgetError()
    try:
        result = Decimal(str(value))
        if not result.is_finite() or result < 0 or len(result.as_tuple().digits) > 24 or abs(result.as_tuple().exponent) > 18:
            raise ValueError()
        return result
    except Exception:
        raise BudgetError() from None


class BudgetLedger:
    def __init__(self, settings):
        self.path = Path(settings.ledger_path)
        self.limit = amount(settings.max_cost_usd)
        self.settings = settings
        self.smoke = settings.spending_policy
        self.model_limits={hashlib.sha256(model.encode()).hexdigest():amount(policy.max_cost_usd)
            for model,policy in settings.model_policies.items()}
        policy = settings.model_dump(mode='json', exclude={'key_file', 'ledger_path'})
        # Preserve fingerprints of pre-migration ledgers when the new mode is absent.
        if policy.get('controlled_benchmark') is None:policy.pop('controlled_benchmark',None)
        self.policy = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).hexdigest()

    def _validate(self, db):
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:raise BudgetError()
        if db.execute('PRAGMA user_version').fetchone()[0] != SCHEMA_VERSION:raise BudgetError()
        tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables != {'policy','charges'}:raise BudgetError()
        for table,expected in (('policy',('id','fingerprint','halted')),('charges',('request_id','reserved','actual','status'))):
            columns=db.execute('PRAGMA table_info('+table+')').fetchall()
            if tuple(r[1] for r in columns)!=expected or columns[0][5]!=1:raise BudgetError()
        policy=db.execute('SELECT id, fingerprint, halted FROM policy').fetchall()
        if len(policy)!=1 or policy[0][0]!=1 or policy[0][1]!=self.policy or policy[0][2] not in (0,1):raise BudgetError()
        total=Decimal(0)
        with localcontext() as ctx:
            ctx.prec=80
            for request_id,reserved,actual,status in db.execute('SELECT * FROM charges'):
                if not isinstance(request_id,str) or not request_id or status not in ('reserved','settled','overrun'):raise BudgetError()
                reserve=amount(reserved)
                if reserve<=0:raise BudgetError()
                cost=amount(actual) if actual is not None else None
                if status=='settled' and (cost is None or cost>reserve):raise BudgetError()
                if status=='overrun' and (cost is None or cost<=reserve or not policy[0][2]):raise BudgetError()
                total+=cost if status=='settled' else reserve
            if total>self.limit and not policy[0][2]:raise BudgetError()

    @contextmanager
    def transaction(self):
        db=None
        try:
            # mode=rw cannot create a missing database, including after a restart.
            db=sqlite3.connect(self.path.resolve().as_uri()+'?mode=rw',uri=True,timeout=30,isolation_level=None)
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            self._validate(db)
            yield db
            db.commit()
        except BudgetExhausted:
            if db is not None:db.rollback()
            raise
        except Exception:
            if db is not None:db.rollback()
            raise BudgetError() from None
        finally:
            if db is not None:db.close()

    def verify(self):
        with self.transaction() as db:
            if db.execute('SELECT halted FROM policy WHERE id=1').fetchone()[0]:raise BudgetError()
            if db.execute("SELECT 1 FROM charges WHERE status!='settled'").fetchone():raise BudgetError()

    def reserve(self, request_id, maximum, *, model=None):
        maximum = amount(maximum)
        with localcontext() as ctx, self.transaction() as db:
            ctx.prec = 80
            if db.execute('SELECT halted FROM policy WHERE id=1').fetchone()[0]:
                raise BudgetError()
            # A pending request may have reached the provider. Never assume it is free.
            if db.execute("SELECT 1 FROM charges WHERE status != 'settled'").fetchone():
                raise BudgetError()
            if db.execute('SELECT 1 FROM charges WHERE request_id=?',(request_id,)).fetchone():raise BudgetError()
            spent = sum((amount(r[0]) for r in db.execute('SELECT actual FROM charges')), Decimal(0))
            if spent + maximum > self.limit:
                raise BudgetExhausted()
            if self.model_limits:
                prefix=hashlib.sha256(model.encode()).hexdigest() if isinstance(model,str) else ''
                if prefix not in self.model_limits or not request_id.startswith(prefix+':'):raise BudgetError()
                model_spent=sum((amount(cost) for rid,cost in db.execute('SELECT request_id,actual FROM charges')
                                 if rid.startswith(prefix+':')),Decimal(0))
                if model_spent+maximum>self.model_limits[prefix]:raise BudgetExhausted()
            db.execute('INSERT INTO charges VALUES (?, ?, NULL, ?)', (request_id, str(maximum), 'reserved'))

    def settle(self, request_id, reported):
        cost = amount(reported)
        exceeded = False
        with self.transaction() as db:
            if db.execute('SELECT halted FROM policy WHERE id=1').fetchone()[0]:raise BudgetError()
            row = db.execute('SELECT reserved, status FROM charges WHERE request_id=?', (request_id,)).fetchone()
            if row is None or row[1] != 'reserved':
                raise BudgetError()
            exceeded = cost > amount(row[0])
            db.execute('UPDATE charges SET actual=?, status=? WHERE request_id=?',
                       (str(cost), 'overrun' if exceeded else 'settled', request_id))
            if exceeded:
                db.execute('UPDATE policy SET halted=1 WHERE id=1')
        if exceeded:
            raise BudgetError()

    def reserve_smoke(self,request_id,observed_usage,*,model):
        """Reserve remaining local allowance, NOT a proven maximum provider charge.

        The same durable pending row excludes all other requests on this ledger.
        Ordering and a five-request allowlist prevent scope expansion across runs.
        """
        usage=amount(observed_usage)
        with self.transaction() as db:
            if self.smoke is None:raise BudgetError()
            full=self.settings.controlled_benchmark
            if full:
                if not full.ready(self.settings,[model]):raise BudgetError()
            elif model!=self.smoke.model:raise BudgetError()
            if db.execute('SELECT halted FROM policy').fetchone()[0]:raise BudgetError()
            rows=db.execute('SELECT request_id,actual,status FROM charges').fetchall()
            if any(status!='settled' for _,_,status in rows):raise BudgetError()
            prefix=hashlib.sha256(model.encode()).hexdigest()+':'
            allowed=full.ordered_requests() if full else [prefix+h for h in self.smoke.request_sha256]
            if len(rows)>=len(allowed) or not request_id.startswith(prefix) or {r[0] for r in rows}!=set(allowed[:len(rows)]) or request_id!=allowed[len(rows)]:raise BudgetError()
            spent=sum((amount(r[1]) for r in rows),Decimal(0))
            if abs(usage-self.smoke.baseline_key_usage-spent)>Decimal('0.000000001'):raise BudgetError()
            maximum=min(Decimal(12)-usage,self.limit-spent)
            if maximum<=0:raise BudgetExhausted()
            db.execute('INSERT INTO charges VALUES (?,?,NULL,?)',(request_id,str(maximum),'reserved'))
            return maximum

    def migrate_policy(self,new_settings,persist,*,operator_confirmed=False,expected_charges_sha256=None):
        """Explicit offline migration. No charge mutation and no automatic initialization.

        The caller durably stages old/new artifacts before replacing files under
        this transaction. Any partial write leaves a fingerprint mismatch and
        blocks dispatch until the explicit migration is resumed.
        """
        new=BudgetLedger(new_settings);full=new_settings.controlled_benchmark
        old=self.settings.controlled_smoke
        if not (operator_confirmed and old and not self.settings.controlled_benchmark and full
            and full.valid_scope(new_settings) and new.path.resolve()==self.path.resolve()
            and full.baseline_key_usage==old.baseline_key_usage and full.selection_sha256==old.selection_sha256
            and full.request_sha256[old.model][:5]==old.request_sha256
            and new_settings.provider_spending_protection==self.settings.provider_spending_protection):raise BudgetError()
        with self.transaction() as db:
            if db.execute('SELECT halted FROM policy').fetchone()[0]:raise BudgetError()
            rows=db.execute('SELECT request_id,actual,status FROM charges').fetchall()
            if any(status!='settled' for _,_,status in rows):raise BudgetError()
            if len(rows)>5 or {r[0] for r in rows}!=set(full.ordered_requests()[:len(rows)]):raise BudgetError()
            if expected_charges_sha256 is not None:
                from krugradeai.training_data import canonical,digest
                charges=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
                if digest(canonical(charges))!=expected_charges_sha256:raise BudgetError()
            total=sum((amount(r[1]) for r in rows),Decimal(0))
            if total>new.limit or full.baseline_key_usage+total>=12:raise BudgetError()
            persist()
            db.execute('UPDATE policy SET fingerprint=? WHERE id=1',(new.policy,))
            new._validate(db)


    def activate_policy(self,new_settings,persist,*,operator_confirmed=False,expected_charges_sha256=None,pricing_evidence=None):
        """Only approve existing route evidence; never extend expiry or spending."""
        from krugradeai.openrouter_evaluation import BENCHMARK_MODELS
        from krugradeai.training_data import canonical,digest
        old=self.settings.controlled_benchmark;new=new_settings.controlled_benchmark
        if not (operator_confirmed and old and new and new.ready(new_settings,list(BENCHMARK_MODELS))):raise BudgetError()
        baseline=self.settings
        if pricing_evidence is not None:
            from krugradeai.openrouter_evaluation import bind_pricing_evidence
            baseline=bind_pricing_evidence(baseline,pricing_evidence)
        before=baseline.model_dump(mode='json');after=new_settings.model_dump(mode='json')
        for data in (before,after):
            data['controlled_benchmark'].pop('byok_excluded_by_operator')
            data['controlled_benchmark'].pop('approval_sha256')
        if before!=after:raise BudgetError()
        target=BudgetLedger(new_settings)
        with self.transaction() as db:
            if db.execute('SELECT halted FROM policy').fetchone()[0]:raise BudgetError()
            rows=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
            if any(r[3]!='settled' for r in rows):raise BudgetError()
            if {r[0] for r in rows}!=set(new.ordered_requests()[:len(rows)]):raise BudgetError()
            if expected_charges_sha256 is not None and digest(canonical(rows))!=expected_charges_sha256:raise BudgetError()
            if old.baseline_key_usage+sum((amount(r[2]) for r in rows),Decimal(0))>=12:raise BudgetError()
            persist()
            db.execute('UPDATE policy SET fingerprint=? WHERE id=1',(target.policy,))
            target._validate(db)


    def renew_authorization(self,new_settings,persist,*,operator_confirmed=False,expected_charges_sha256=None,model='google/gemini-4-argon'):
        """Explicit expiry-only renewal; preserve every charge and financial control."""
        from krugradeai.training_data import canonical,digest
        old=self.settings.controlled_benchmark;new=new_settings.controlled_benchmark
        if not (model in ('google/gemini-4-argon','anthropic/claude-fable-5.1') and operator_confirmed and old and new and new.expires_at>old.expires_at
                and new.ready(new_settings,[model])):raise BudgetError()
        before=self.settings.model_dump(mode='json');after=new_settings.model_dump(mode='json')
        for value in (before,after):
            value['controlled_benchmark'].pop('expires_at');value['controlled_benchmark'].pop('approval_sha256')
        if before!=after:raise BudgetError()
        target=BudgetLedger(new_settings)
        with self.transaction() as db:
            if db.execute('SELECT halted FROM policy').fetchone()[0]:raise BudgetError()
            rows=db.execute('SELECT request_id,reserved,actual,status FROM charges ORDER BY request_id').fetchall()
            if any(r[3]!='settled' for r in rows) or len(rows)>50:raise BudgetError()
            if model=='anthropic/claude-fable-5.1' and len(rows)!=50:raise BudgetError()
            if {r[0] for r in rows}!=set(new.ordered_requests()[:len(rows)]):raise BudgetError()
            if expected_charges_sha256 is not None and digest(canonical(rows))!=expected_charges_sha256:raise BudgetError()
            if old.baseline_key_usage+sum((amount(r[2]) for r in rows),Decimal(0))>=12:raise BudgetError()
            persist()
            db.execute('UPDATE policy SET fingerprint=? WHERE id=1',(target.policy,))
            target._validate(db)

    def halt(self, request_id=None, reported=None):
        with self.transaction() as db:
            if request_id is not None and reported is not None:
                cost=amount(reported)
                row=db.execute('SELECT reserved,status FROM charges WHERE request_id=?',(request_id,)).fetchone()
                if row is None:raise BudgetError()
                if row[1]=='reserved':
                    db.execute('UPDATE charges SET actual=?,status=? WHERE request_id=?',
                        (str(cost),'overrun' if cost>amount(row[0]) else 'reserved',request_id))
            db.execute('UPDATE policy SET halted=1 WHERE id=1')

    def recover_charge(self,request_id,reported,observed_key_usage,persist,*,operator_confirmed=False):
        """Explicit evidence-reconciled recovery; never called by normal evaluation.

        Checkpoint/receipt writes finish while the SQLite transaction holds the
        global lock. A failed write or crash before commit leaves the halt intact.
        """
        if not operator_confirmed or self.smoke is None:raise BudgetError()
        cost=amount(reported);usage=amount(observed_key_usage)
        with self.transaction() as db:
            row=db.execute('SELECT reserved,actual,status FROM charges WHERE request_id=?',(request_id,)).fetchone()
            if row is None or row[2] not in ('reserved','settled') or row[1] is None:raise BudgetError()
            if amount(row[1])!=cost or cost>amount(row[0]):raise BudgetError()
            if db.execute("SELECT 1 FROM charges WHERE request_id!=? AND status!='settled'",(request_id,)).fetchone():raise BudgetError()
            total=sum((amount(r[0]) for r in db.execute('SELECT actual FROM charges')),Decimal(0))
            if total>self.limit or usage>=12 or abs(usage-self.smoke.baseline_key_usage-total)>Decimal('0.000000001'):raise BudgetError()
            persist()  # Guarded durable receipt, checkpoint and manifest before unlock.
            db.execute("UPDATE charges SET status='settled' WHERE request_id=?",(request_id,))
            db.execute('UPDATE policy SET halted=0 WHERE id=1')


SCHEMA_VERSION=2
SCHEMA=(
    'CREATE TABLE policy (id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT NOT NULL, halted INTEGER NOT NULL CHECK(halted IN (0,1)))',
    "CREATE TABLE charges (request_id TEXT PRIMARY KEY, reserved TEXT NOT NULL, actual TEXT, status TEXT NOT NULL CHECK(status IN ('reserved','settled','overrun')))"
)


def initialize_ledger(settings, *, operator_confirmed=False):
    """Explicit operator operation; never called by evaluation or automatic recovery.

    Failure leaves an unusable file for manual investigation, never replaces data.
    """
    models=[settings.controlled_smoke.model] if settings.controlled_smoke else list(settings.model_pricing)
    if not operator_confirmed or not settings.model_pricing or settings.readiness_errors(models):
        raise BudgetError()
    ledger=BudgetLedger(settings)
    db=None
    try:
        ledger.path.parent.mkdir(parents=True,exist_ok=True)
        fd=os.open(ledger.path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        os.close(fd)
        db=sqlite3.connect(ledger.path,isolation_level=None)
        db.execute('PRAGMA synchronous=FULL');db.execute('BEGIN IMMEDIATE')
        for statement in SCHEMA:db.execute(statement)
        db.execute('PRAGMA user_version='+str(SCHEMA_VERSION))
        db.execute('INSERT INTO policy VALUES (1,?,0)',(ledger.policy,))
        db.commit()
    except Exception:
        if db is not None:db.rollback()
        raise BudgetError() from None
    finally:
        if db is not None:db.close()
    ledger.verify()


def ensure_initialized(settings, *, operator_confirmed=False):
    """Explicit, repeatable operator action; existing ledgers are only verified."""
    models=[settings.controlled_smoke.model] if settings.controlled_smoke else list(settings.model_pricing)
    if not operator_confirmed or settings.readiness_errors(models):
        raise BudgetError()
    ledger=BudgetLedger(settings)
    if ledger.path.exists():
        ledger.verify()
        return
    # Exclusive creation handles concurrent initialization; never overwrite/reset.
    initialize_ledger(settings,operator_confirmed=True)


def main():
    import argparse
    from krugradeai.evaluation_config import load_config
    parser=argparse.ArgumentParser(description='Explicit benchmark ledger initialization; never resets existing charges')
    parser.add_argument('--config',required=True)
    parser.add_argument('--initialize',action='store_true',required=True)
    parser.add_argument('--operator-confirmed',action='store_true',required=True)
    args=parser.parse_args()
    try:
        config=load_config(args.config,env={})
        ensure_initialized(config.openrouter,operator_confirmed=args.operator_confirmed)
    except Exception:
        parser.exit(1,'Ledger initialization blocked; verify approved policy and existing ledger integrity.\n')
    print('Ledger initialized or existing ledger verified; no charges reset.')


if __name__=='__main__':main()
