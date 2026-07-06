import json as _json
import re as _re
from pathlib import Path as _Path

def _load_judge_rules(max_rules: int = 8, image_path: str = None, query: str = None, vision_desc: str = None) -> list:
    try:
        root = __import__("os").environ.get("CRAG_ROOT", ".")
        log_path = _Path(root) / "outputs" / "judge_log.jsonl"
        if not log_path.exists():
            return []

        records = []
        with open(log_path, encoding="utf-8") as fh:
            raw = fh.read()
        for block in raw.split("---"):
            block = block.strip()
            if not block:
                continue
            try:
                records.append(_json.loads(block))
            except Exception:
                for line in block.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(_json.loads(line))
                    except Exception:
                        continue

        def _relevance_score(rule_text, query_text, vision_text):
            rule_words = set(rule_text.lower().split())
            query_words = set((query_text or "").lower().split())
            vision_words = set((vision_text or "").lower().split())
            
            query_overlap = len(rule_words & query_words) / max(len(rule_words), 1)
            vision_overlap = len(rule_words & vision_words) / max(len(rule_words), 1)
            
            return query_overlap * 0.5 + vision_overlap * 0.5
        
        def _vision_similarity(orig_vision, curr_vision):
            if not orig_vision or not curr_vision:
                return 0.0
            orig_words = set(orig_vision.lower().split())
            curr_words = set(curr_vision.lower().split())
            intersection = len(orig_words & curr_words)
            union = len(orig_words | curr_words)
            return intersection / max(union, 1)
        
        scored_rules = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            judgment = rec.get("judgment", {})
            if judgment.get("skipped") or judgment.get("overall_quality") is None:
                continue

            suggested = judgment.get("suggested_rules", [])
            tiers = judgment.get("rule_tiers", [])
            priorities = judgment.get("rule_priority", [])

            if not tiers:
                tiers = ["general_rule"] * len(suggested)
            if not priorities:
                priorities = ["medium"] * len(suggested)

            for rule, tier, prio in zip(suggested, tiers, priorities):
                rule = rule.strip()
                if not rule:
                    continue
                
                if tier == "general_rule":
                    keep = True
                elif tier == "image_specific":
                    orig_vision = rec.get("vision_desc_snippet", "")
                    sim = _vision_similarity(orig_vision, vision_desc or "")
                    keep = sim > 0.70
                else:
                    keep = False
                
                if not keep:
                    continue
                
                score = _relevance_score(rule, query or "", vision_desc or "")
                scored_rules.append((rule, score))
        
        scored_rules.sort(key=lambda x: x[1], reverse=True)
        result = [rule for rule, score in scored_rules if score > 0.1][:max_rules]
        
        if result:
            print(f"[LLM Judge] Loaded {len(result)} rules by relevance (query+vision overlap).")
        return result

    except Exception as e:
        print(f"[LLM Judge] Could not load rules: {e}")
        return []


def _load_pattern_rules(road_context: dict = None) -> list:
    root = __import__("os").environ.get("CRAG_ROOT", ".")
    rule_path = _Path(root) / "pattern_rules.json"

    if not rule_path.exists():
        import os as _os
        rule_path = _Path(_os.path.dirname(_os.path.abspath(__file__))).parent / "pattern_rules.json"
    if not rule_path.exists():
        return []

    try:
        with open(rule_path, encoding="utf-8") as fh:
            rules = _json.load(fh)
    except Exception as e:
        print(f"[PatternRules] Could not load pattern_rules.json: {e}")
        return []

    if not isinstance(rules, list):
        return []

    def _matches(rule: dict) -> bool:
        if road_context is None:
            return True
        conds = rule.get("trigger_conditions", {})
        if not conds:
            return True

        allowed_classes = conds.get("road_class", [])
        if allowed_classes:
            rc = (road_context.get("road_class") or "").lower()
            if not any(c.lower() in rc for c in allowed_classes):
                return False

        speed_cond = conds.get("speed_environment", "")
        if speed_cond:
            speed_str = road_context.get("speed_environment") or road_context.get("speed", "") or ""
            nums = _re.findall(r'\d+', str(speed_str))
            cond_nums = _re.findall(r'\d+', speed_cond)
            if nums and cond_nums:
                actual = int(nums[0])
                threshold = int(cond_nums[0])
                if ">=" in speed_cond and actual < threshold:
                    return False
                if "<=" in speed_cond and actual > threshold:
                    return False
                if ">" in speed_cond and ">=" not in speed_cond and actual <= threshold:
                    return False
                if "<" in speed_cond and "<=" not in speed_cond and actual >= threshold:
                    return False
        return True

    matched = []
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        if not _matches(rule):
            continue
        r = rule.get("rule", {})
        dont = r.get("do_not_generate", [])
        replacement = r.get("replacement_behavior", "")
        exception = r.get("exception_condition", "")
        reason = rule.get("reason", "")
        pattern = rule.get("failure_pattern", "")

        parts = [f"[PATTERN RULE — {pattern}]  {reason}"]
        if dont:
            parts.append(f"  DO NOT generate: {', '.join(dont)}.")
        if replacement:
            parts.append(f"  INSTEAD: {replacement}.")
        if exception:
            parts.append(f"  EXCEPTION: {exception}.")
        matched.append(" ".join(parts))

    return matched
