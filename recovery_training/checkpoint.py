"""Read portable policy schema names from current and platform-prefixed checkpoints."""

POLICY_SCHEMAS = {
    "standing-impulses-v1",
    "getup-ppo-v1",
    "reference-getup-ppo-v1",
    "reference-getup-bc-v1",
}


def policy_format(checkpoint):
    name = checkpoint.get("format")
    if not isinstance(name, str) or name in POLICY_SCHEMAS:
        return name
    _, _, suffix = name.partition("-")
    return suffix if suffix in POLICY_SCHEMAS else name
