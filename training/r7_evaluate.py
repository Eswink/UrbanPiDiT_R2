"""Bounded local checkpoint/persistence/adaptive evaluation with provenance."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import time
import torch
from torch import nn
from data.r7_zarr_dataset import ZarrAtmosWindowDataset
from data.r7_store import validate_record
from data.r7_evaluation import (RolloutStoreScan,ZarrRolloutDataset,fit_training_climatology,
                                normalized_climatology)
from model.r7_rollout import autoregressive_rollout,rollout_model_input
from .r7_experiment import make_model,load_checkpoint,dataset_identity,select_device
from .r7_rollout_metrics import RolloutRMSEAccumulator
from .r7_rollout_moments import RolloutMomentAccumulator
from .r7_acc import RolloutACCAccumulator
from .r7_climatology_skill import RolloutClimatologySkillAccumulator,verify_acc_skill_consistency


class Persistence(nn.Module):
    def forward(self,batch):
        from types import SimpleNamespace
        return SimpleNamespace(forecast=batch['coarse_history'][:,-1].clone())


class EvaluationPreparation:
    """Per-arm evaluation inputs that do not depend on the requested lead.

    ``evaluate_local`` rebuilt every one of these inside each call, so a sweep that scores
    one lead at a time re-validated the whole held-out manifest against the store and
    re-read the store's entire training climatology once per lead -- both large next to
    the rollout loop, and neither a function of the lead. A driver with several leads
    builds this once per arm and hands the same object to each lead. It changes nothing
    about what is computed: the reader, the store scan and the climatology are the same
    objects ``evaluate_local`` would have built for itself.
    """

    def __init__(self, manifest, *, step_hours=6, deadline=None):
        self.manifest = Path(manifest)
        self.step_hours = step_hours
        if deadline is not None:
            _check_deadline(deadline)
        self.reader = ZarrAtmosWindowDataset(self.manifest)
        self.splits = {record['split'] for record in self.reader.records}
        stores = {record['store_path'] for record in self.reader.records}
        if len(self.splits) != 1 or len(stores) != 1 or next(iter(self.splits)) not in ('val', 'test'):
            raise ValueError('one held-out split and one store per evaluation')
        self.root = self.reader._store(self.reader.records[0])
        for record in self.reader.records:
            validate_record(self.root, record)
        store = Path(next(iter(stores)))
        self.store = store if store.is_absolute() else (self.manifest.parent / store).resolve()
        self.history_steps = len(self.reader.records[0]['history_indices'])
        self.scan = RolloutStoreScan(self.store, split=next(iter(self.splits)),
                                     history_steps=self.history_steps, step_hours=step_hours)
        self._climatology = None

    def climatology(self, deadline=None):
        """The train-only climatology, fitted once and then reused by every lead.

        Fitted lazily rather than in the constructor so the deadline contract is unchanged:
        no heavy setup may run after the deadline has passed, and this fit is the heavy part.
        The check therefore stays exactly where it always was, immediately before the fit.
        """
        if self._climatology is None:
            if deadline is not None:
                _check_deadline(deadline)
            self._climatology = fit_training_climatology(self.store)
        return self._climatology

    def matches(self, manifest, step_hours):
        """Whether this preparation was built for exactly this manifest and step."""
        return Path(manifest) == self.manifest and step_hours == self.step_hours

    def dataset(self, lead_hours):
        """The rollout dataset for exactly these horizons, over the shared store scan."""
        return ZarrRolloutDataset(self.store, split=next(iter(self.splits)), lead_hours=lead_hours,
                                  history_steps=self.history_steps, step_hours=self.step_hours,
                                  scan=self.scan)



def _check_deadline(deadline):
    if time.perf_counter() >= deadline:
        raise RuntimeError('local evaluation deadline exceeded')


def _project(prediction, projection):
    """Apply a parameter-free physical constraint to a scored forecast.

    The readout arm has to be scored by **this** function with **this** flag, not by a second
    scoring path: a re-implemented loop would differ from the control in the harness as well as in
    the projection, and the contrast would no longer isolate the constraint. ``None`` returns the
    tensor it was handed, so the control path is untouched bit for bit.
    """
    return prediction if projection is None else projection(prediction)


def _moments(ds, normalized):
    """The bias/amplitude/correlation accumulator, on the same std and units as ``rmse``.

    The decomposition answers *what* a metric move is made of, which a scalar per-case MSE cannot:
    the same increase can be a shifted mean, a flattened amplitude or a decorrelated pattern. It
    reads nothing new and changes no reported number, so it lives behind this constructor rather
    than in ``evaluate_local``'s body, which is at R-052's cap.
    """
    return RolloutMomentAccumulator(ds.lead_hours,ds.names,
        training_std=None if normalized else ds.std)


def _moment_provenance(moments):
    return {'kind':'mse-bias-amplitude-correlation-v1','rows':moments.rows(),
        'identity':'MSE = bias^2 + (sigma_f - sigma_t)^2 + 2*sigma_f*sigma_t*(1 - r)',
        'scope':('area-weighted with the same lat weights and std as rmse.csv; the components sum '
                 'to the registered MSE per cell, checked by the row-level closes flag')}


def _write_skill_tables(out, ds, skill, rmse, acc):
    skills=skill.compute()
    # Fail closed if the two accumulators ever disagree on units again: this file
    # exists to be compared against rmse.csv, and a silent label mismatch is
    # exactly how a normalized baseline got read as a physical one.
    if tuple(skill.units)!=tuple(rmse.units):
        raise ValueError(f'climatology skill units {skill.units} do not match forecast units {rmse.units}')
    with (out/'climatology_skill.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['lead_hours','variable','rmse_forecast','rmse_climatology',
            'mse_skill','unit','n_initializations'])
        for i,lead in enumerate(ds.lead_hours):
            for j,name in enumerate(ds.names):
                forecast=float(skills['rmse_forecast'][i,j])
                climatology_rmse=float(skills['rmse_climatology'][i,j])
                value=float(skills['mse_skill'][i,j])
                writer.writerow([lead,name,forecast,climatology_rmse,
                    value if torch.isfinite(skills['mse_skill'][i,j]) else '',
                    skill.units[j],skill.initializations])
    values=acc.compute()
    with (out/'acc.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['lead_hours','variable','pooled_acc','status','n_initializations'])
        for i,lead in enumerate(ds.lead_hours):
            for j,name in enumerate(ds.names):
                value=float(values[i,j])
                writer.writerow([lead,name,value if torch.isfinite(values[i,j]) else '',
                    'defined' if torch.isfinite(values[i,j]) else 'undefined_zero_anomaly_energy',acc.initializations])
    return skills


@torch.no_grad()
def evaluate_local(manifest,*,output_dir,checkpoint=None,lead_hours=(6,12,24,48,72),
                   step_hours=6,max_samples=32,device_name='cpu',normalized=False,reasoning_steps=None,
                   controller_checkpoint=None,min_reasoning_steps=1,force_full_depth=False,
                   policy_selection=None,validation_thresholds=None,boundary_margins=None,
                   baseline=None,deadline=None,process_scale_sidecar=None,prepared=None,
                   projection=None):
    if isinstance(max_samples,bool) or not isinstance(max_samples,int) or max_samples<1:
        raise ValueError('max_samples must be a positive explicit cap')
    if baseline not in (None,'persistence','climatology'):
        raise ValueError("baseline must be None, 'persistence' or 'climatology'")
    if baseline is not None and checkpoint:
        raise ValueError('a parameter-free baseline takes no checkpoint')
    if process_scale_sidecar is not None and not checkpoint:
        raise ValueError('a scale sidecar requires its new diagnostic checkpoint')
    if controller_checkpoint and not checkpoint:
        raise ValueError('controller evaluation requires its parent checkpoint')
    if force_full_depth and not controller_checkpoint:
        raise ValueError('force_full_depth requires a controller checkpoint')
    if (policy_selection is not None or validation_thresholds is not None) and not controller_checkpoint:
        raise ValueError('halting policy requires a controller checkpoint')
    if policy_selection is not None and (validation_thresholds is not None or reasoning_steps is not None or min_reasoning_steps!=1 or force_full_depth):
        raise ValueError('frozen selected policy cannot be overridden')
    if deadline is not None:
        _check_deadline(deadline)
    if prepared is not None and not prepared.matches(manifest,step_hours):
        raise ValueError('the prepared evaluation belongs to a different manifest or step')
    prep=prepared if prepared is not None else EvaluationPreparation(manifest,step_hours=step_hours,
                                                                    deadline=deadline)
    manifest=prep.manifest
    reader=prep.reader
    splits=prep.splits
    root=prep.root
    store=prep.store
    if validation_thresholds is not None and splits!={'val'}:
        raise ValueError('threshold overrides are validation-only; freeze a selection before test')
    ds=prep.dataset(lead_hours)
    allowed={r['init_time'] for r in reader.records}
    ds.windows=[w for w in ds.windows if ds.times[w[0][-1]].isoformat() in allowed]
    if not ds.windows:
        raise ValueError('manifest has no complete requested rollout windows')
    if not normalized and any(u in ('unknown','') for u in ds.units):
        raise ValueError('physical units missing; audit source or explicitly use normalized metrics')
    device=select_device(device_name)
    inference={}
    checkpoint_hash=training_identity=controller_hash=selection_hash=None
    controller_policy=effective_policy=intervention=None
    process_sidecar_identity=None
    if deadline is not None:
        _check_deadline(deadline)
    if checkpoint:
        saved=load_checkpoint(checkpoint)
        contract=saved['contract']
        from .r7_process_training_contract import verify_evaluation_sidecar
        process_sidecar_identity=verify_evaluation_sidecar(contract,process_scale_sidecar,
            evaluation_store=store,evaluation_root=root)
        training_identity,_=dataset_identity(manifest.parent/'train.jsonl')
        if training_identity!=contract['data_identity']:
            raise ValueError('checkpoint training data/normalization identity mismatch')
        model=make_model(contract['kind'],contract['model'])
        intervention=contract.get('intervention')
        if intervention is not None:
            from .r7_frozen_z_intervention import install_frozen_z,validate_frozen_z
            install_frozen_z(model,intervention)
        model.load_state_dict(saved['model'],strict=True)
        if intervention is not None:
            validate_frozen_z(model,intervention)
        if controller_checkpoint:
            if contract['kind']!='process':
                raise ValueError('adaptive controller needs a process checkpoint')
            from .r7_calibration_runner import load_calibrated_adapter,file_sha256
            from .r7_policy_selection import validate_policy,load_selection
            model,controller_policy=load_calibrated_adapter(model,controller_checkpoint,
                parent_checkpoint=checkpoint,training_identity=training_identity)
            controller_hash=file_sha256(controller_checkpoint)
            effective_policy=dict(gain_threshold=float(model.gain_threshold),
                probability_threshold=float(model.probability_threshold),
                max_steps=controller_policy['max_steps'] if reasoning_steps is None else reasoning_steps,
                min_steps=min_reasoning_steps,force_full_depth=bool(force_full_depth))
            if validation_thresholds is not None:
                if len(validation_thresholds)!=2:
                    raise ValueError('two validation thresholds required')
                effective_policy.update(gain_threshold=validation_thresholds[0],probability_threshold=validation_thresholds[1])
            if policy_selection is not None:
                effective_policy,selection_hash=load_selection(policy_selection,
                    parent_sha256=file_sha256(checkpoint),controller_sha256=controller_hash,training_identity=training_identity,
                    evaluation_metadata=dict(channels=list(ds.names),units=['normalized']*len(ds.names) if normalized else list(ds.units),
                        lead_hours=list(ds.lead_hours),step_hours=step_hours))
                if effective_policy['max_steps']!=controller_policy['max_steps']:
                    raise ValueError('selected policy exceeds or differs from calibrated maximum depth')
            validate_policy(effective_policy)
            model.gain_threshold.fill_(effective_policy['gain_threshold'])
            model.probability_threshold.fill_(effective_policy['probability_threshold'])
            effective_policy.update(gain_threshold=float(model.gain_threshold),probability_threshold=float(model.probability_threshold))
            inference={k:effective_policy[k] for k in ('max_steps','min_steps','force_full_depth')}
        elif contract['kind']!='native':
            inference['reasoning_steps']=contract['steps'] if reasoning_steps is None else reasoning_steps
        checkpoint_hash=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        if deadline is not None:
            _check_deadline(deadline)
        clim=prep.climatology(deadline)
        model=model.to(device).eval()
    else:
        if deadline is not None:
            _check_deadline(deadline)
        clim=prep.climatology(deadline)
        model=None if baseline=='climatology' else Persistence().to(device).eval()
    rmse=RolloutRMSEAccumulator(ds.lead_hours,ds.names,
        training_std=None if normalized else ds.std,units=None if normalized else ds.units)
    acc=RolloutACCAccumulator(ds.lead_hours,ds.names)
    # Climatology as an explicit forecast baseline on exactly these cases (#64 D-3): it takes the
    # same training_std/units contract as the forecast RMSE, because without it its RMSE columns
    # were normalized numbers stamped with physical units, silently breaking every
    # forecast-vs-climatology ratio built from that file.
    skill=RolloutClimatologySkillAccumulator(ds.lead_hours,ds.names,
        training_std=None if normalized else ds.std,units=None if normalized else ds.units)
    boundary=None
    if boundary_margins is not None:
        from .r7_boundary_metrics import BoundaryRMSEAccumulator,boundary_masks
        boundary_masks(int(root['state'].shape[-2]),int(root['state'].shape[-1]),boundary_margins)
        boundary=BoundaryRMSEAccumulator(ds.lead_hours,ds.names,margins=boundary_margins,
            training_std=None if normalized else ds.std,units=None if normalized else ds.units)
    # See ``_moments``: per-case MSE cannot say whether a move is bias, amplitude or correlation.
    moments=_moments(ds,normalized)
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=False)
    initializations=[]
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    started=time.perf_counter()
    for i in range(min(max_samples,len(ds))):
        if deadline is not None:
            _check_deadline(deadline)
        sample=ds[i]
        climate=normalized_climatology(clim,sample['valid_times'],ds.mean,ds.std).unsqueeze(0)
        if baseline=='climatology':
            # A climatology is not a roll-out: one fixed field per valid time, broadcast over
            # the batch, so it must not go through autoregressive_rollout.
            prediction=climate.clone()
            steps=[0]
        else:
            initial=rollout_model_input(sample,lead_hours=float(sample['lead_time_hours']),device=device)
            trajectory=autoregressive_rollout(model,initial,lead_hours=ds.lead_hours,
                step_hours=step_hours,history_interval_hours=step_hours,inference_kwargs=inference)
            prediction=trajectory.forecasts.cpu()
            steps=trajectory.cumulative_reasoning_steps.cpu().tolist()[0]
        prediction=_project(prediction,projection)
        targets=sample['rollout_targets'].unsqueeze(0)
        rmse.update(prediction,targets,sample['latitude'])
        moments.update(prediction,targets,sample['latitude'])
        acc.update(prediction,targets,climate,sample['latitude'])
        skill.update(prediction,targets,climate,sample['latitude'])
        if boundary is not None:
            boundary.update(prediction,targets,sample['latitude'])
        case=RolloutRMSEAccumulator(ds.lead_hours,ds.names,
            training_std=None if normalized else ds.std,units=None if normalized else ds.units)
        case.update(prediction,targets,sample['latitude'])
        initializations.append({'init_time':sample['init_time'],'valid_times':sample['valid_times'],
            'mse':case.compute().square().tolist(),
            'cumulative_reasoning_steps':steps})
    if deadline is not None:
        _check_deadline(deadline)
    if device.type=='cuda':
        torch.cuda.synchronize(device)
    rmse.write_csv(out/'rmse.csv')
    if boundary is not None:
        boundary.write_csv(out/'boundary_rmse.csv')
    skills=_write_skill_tables(out,ds,skill,rmse,acc)
    provenance={'scientific_claim':False,'checkpoint_sha256':checkpoint_hash,'training_identity':training_identity,
        'parameter_free_baseline':baseline,'trainable_parameters':0 if baseline else None,
        'controller_sha256':controller_hash,'controller_policy':controller_policy,'inference_options':inference,
        'halting_policy':effective_policy,'policy_selection_sha256':selection_hash,
        'boundary_scoring':None if boundary is None else {
            'margins_cells':list(boundary.margins),'regions':boundary.regions,
            'scope':'same forecasts; error stratification, not a boundary-forcing intervention'},
        'evaluation_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'source_declaration':root.attrs['source'],'channels':list(ds.names),'units':list(rmse.units),
        'split':ds.split,'lead_hours':list(ds.lead_hours),'step_hours':step_hours,
        'n_available_windows':len(ds),'n_evaluated':len(initializations),'selection':'first N in chronological order; explicit cap',
        'climatology':{'kind':clim['kind'],'training_years':clim['training_years'],
            'bucket_counts':{f'{m:02d}-{h:02d}':n for (m,h),n in clim['counts'].items()},
            'selection':clim['selection'],'n_selected_steps':clim['n_selected_steps'],
            'baseline_table':'climatology_skill.csv',
            'baseline_scope':'rmse_climatology/mse_skill scored on exactly these n_evaluated cases; no cross-variable average'},
        'acc_skill_identity':verify_acc_skill_consistency(acc.compute(),skills['mse_skill']),
        'moment_decomposition':_moment_provenance(moments),
        'initializations':initializations,'elapsed_seconds':time.perf_counter()-started,
        'timing_scope':'whole evaluation loop including IO and metrics, not isolated model latency',
        'deterministic':True,
        'determinism_scope':'no sampling: evaluation is deterministic given checkpoint, manifest and options; no seed field is recorded because none is consumed',
        'note':'offline local evaluation, no future forcing; monthly-hour climatology is not a WeatherBench2 reproduction'}
    if intervention is not None:
        provenance['intervention']=intervention
    if process_sidecar_identity is not None:
        provenance['process_scale_sidecar_identity']=process_sidecar_identity
        provenance['training_protocol_sha256']=contract['process_supervision']['protocol_sha256']
    if deadline is not None:
        _check_deadline(deadline)
    with (out/'provenance.json').open('x',encoding='utf-8') as f:
        json.dump(provenance,f,ensure_ascii=False,indent=2,allow_nan=False)
    return provenance
