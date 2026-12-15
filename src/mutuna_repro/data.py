import tarfile
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

PARTICLE_COLUMNS = [
    "part_px",
    "part_py",
    "part_pz",
    "part_energy",
    "part_deta",
    "part_dphi",
    "part_charge",
    "part_isChargedHadron",
    "part_isNeutralHadron",
    "part_isPhoton",
    "part_isElectron",
    "part_isMuon",
    "part_d0val",
    "part_dzval",
    "part_d0err",
    "part_dzerr",
]
JET_COLUMNS = ["jet_pt", "jet_eta", "jet_phi", "jet_energy"]
FEATURE_NAMES = [
    "deta",
    "dphi",
    "delta_r",
    "log_pt_rel",
    "log_e_rel",
    "log_pt",
    "log_e",
    "charge",
    "is_charged_hadron",
    "is_neutral_hadron",
    "is_photon",
    "is_electron",
    "is_muon",
    "d0val",
    "dzval",
    "d0err",
    "dzerr",
]


def pad_particles(values, max_particles):
    padded = ak.fill_none(ak.pad_none(values, max_particles, clip=True), 0)
    return ak.to_numpy(ak.values_astype(padded, np.float32))


def wrap_phi(delta):
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def build_features(table, max_particles):
    particles = {}
    for name in PARTICLE_COLUMNS:
        particles[name] = pad_particles(table[name], max_particles)
    jet_pt = ak.to_numpy(table["jet_pt"]).astype(np.float32)
    jet_eta = ak.to_numpy(table["jet_eta"]).astype(np.float32)
    jet_phi = ak.to_numpy(table["jet_phi"]).astype(np.float32)
    jet_energy = ak.to_numpy(table["jet_energy"]).astype(np.float32)
    part_pt = np.sqrt(particles["part_px"] ** 2 + particles["part_py"] ** 2)
    mask = part_pt > 0
    order = np.argsort(-part_pt, axis=1)
    for name in particles:
        particles[name] = np.take_along_axis(particles[name], order, axis=1)
    part_pt = np.take_along_axis(part_pt, order, axis=1)
    mask = np.take_along_axis(mask, order, axis=1)
    deta = particles["part_deta"]
    dphi = wrap_phi(particles["part_dphi"])
    delta_r = np.sqrt(deta**2 + dphi**2)
    pt = np.clip(part_pt, 1e-6, None)
    energy = np.clip(particles["part_energy"], 1e-6, None)
    log_pt_rel = np.log(pt / np.clip(jet_pt[:, None], 1e-6, None))
    log_e_rel = np.log(energy / np.clip(jet_energy[:, None], 1e-6, None))
    features = np.stack(
        [
            deta,
            dphi,
            delta_r,
            log_pt_rel,
            log_e_rel,
            np.log(pt),
            np.log(energy),
            particles["part_charge"],
            particles["part_isChargedHadron"],
            particles["part_isNeutralHadron"],
            particles["part_isPhoton"],
            particles["part_isElectron"],
            particles["part_isMuon"],
            particles["part_d0val"],
            particles["part_dzval"],
            particles["part_d0err"],
            particles["part_dzerr"],
        ],
        axis=-1,
    ).astype(np.float32)
    features[~mask] = 0.0
    return features, mask


def class_from_member(name):
    lower = name.lower()
    if ".root" not in lower:
        return None
    if "htobb" in lower or "hbb" in lower:
        return "Hbb"
    if "htocc" in lower or "hcc" in lower:
        return "Hcc"
    if "zjets" in lower or "qcd" in lower:
        return "QCD"
    return None


def extract_members(tar_path, classes):
    wanted = {name: [] for name in classes}
    with tarfile.open(tar_path, "r") as archive:
        for member in archive.getmembers():
            label = class_from_member(member.name)
            if label is not None and label in classes:
                extracted = archive.extractfile(member)
                if extracted is not None:
                    wanted[label].append((member.name, extracted.read()))
    return wanted


def subsample_indices(total, keep, rng):
    return np.sort(rng.choice(total, size=keep, replace=False))


def build_dataset(tar_path, cache_path, config):
    if cache_path.exists():
        loaded = np.load(cache_path)
        return {key: loaded[key] for key in loaded.files}
    raw_members = extract_members(tar_path, config.classes)
    missing = [name for name in config.classes if not raw_members.get(name)]
    if missing:
        raise RuntimeError(f"Missing ROOT members for classes {missing} in {tar_path}")
    rng = np.random.default_rng(config.seed)
    all_features = []
    all_masks = []
    all_labels = []
    for class_index, class_name in enumerate(config.classes):
        class_features = []
        class_masks = []
        for file_index, (member_name, payload) in enumerate(raw_members[class_name]):
            root_path = Path(cache_path).parent / f"jetclass_val_{class_name}_{file_index}.root"
            root_path.parent.mkdir(parents=True, exist_ok=True)
            root_path.write_bytes(payload)
            table = uproot.open(str(root_path))["tree"].arrays(PARTICLE_COLUMNS + JET_COLUMNS)
            features, mask = build_features(table, config.stored_particles)
            class_features.append(features)
            class_masks.append(mask)
            print(f"built {member_name}: {len(features)} jets")
        features = np.concatenate(class_features, axis=0)
        mask = np.concatenate(class_masks, axis=0)
        del class_features
        del class_masks
        keep = subsample_indices(len(features), config.per_class_total, rng)
        all_features.append(features[keep])
        all_masks.append(mask[keep])
        labels = np.full(len(keep), class_index, dtype=np.int64)
        all_labels.append(labels)
        del features
        del mask
    features = np.concatenate(all_features, axis=0)
    mask = np.concatenate(all_masks, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    splits = {}
    offset = 0
    for class_index in range(len(config.classes)):
        class_slice = slice(offset, offset + config.per_class_total)
        order = rng.permutation(config.per_class_total)
        indices = np.arange(offset, offset + config.per_class_total)[order]
        n_train_end = config.train_per_class
        n_val_end = config.train_per_class + config.val_per_class
        splits.setdefault("train", []).append(indices[:n_train_end])
        splits.setdefault("val", []).append(indices[n_train_end:n_val_end])
        splits.setdefault("test", []).append(indices[n_val_end:])
        offset += config.per_class_total
    arrays = {"features": features, "mask": mask.astype(np.uint8), "labels": labels}
    for split_name, parts in splits.items():
        arrays[f"{split_name}_indices"] = np.concatenate(parts)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **arrays)
    return arrays


def get_split(arrays, split_name, max_particles):
    indices = arrays[f"{split_name}_indices"]
    features = arrays["features"][indices][:, :max_particles, :]
    mask = arrays["mask"][indices][:, :max_particles].astype(bool)
    labels = arrays["labels"][indices]
    return features, mask, labels
