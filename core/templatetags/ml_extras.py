import json
from django import template
from django.utils.safestring import mark_safe

register = template.Library()


@register.filter
def replace_underscores(value):
    """Replace underscores with spaces."""
    if isinstance(value, str):
        return value.replace("_", " ")
    return value


@register.filter
def percentage(value, decimals=1):
    """Format a float as a percentage string."""
    try:
        return f"{float(value) * 100:.{int(decimals)}f}%"
    except (ValueError, TypeError):
        return value


@register.filter
def format_metric(value):
    """Smart format a metric value."""
    try:
        v = float(value)
        if abs(v) >= 100:
            return f"{v:,.1f}"
        if abs(v) >= 1:
            return f"{v:.4f}"
        return f"{v:.4f}"
    except (ValueError, TypeError):
        return value


@register.filter
def to_json(value):
    """Convert a Python object to JSON string for use in templates."""
    try:
        return mark_safe(json.dumps(value))
    except (TypeError, ValueError):
        return "null"


@register.filter
def get_item(dictionary, key):
    """Get an item from a dictionary by key."""
    if isinstance(dictionary, dict):
        return dictionary.get(key)
    return None


@register.filter
def multiply(value, arg):
    """Multiply value by arg."""
    try:
        return float(value) * float(arg)
    except (ValueError, TypeError):
        return 0


@register.filter
def subtract(value, arg):
    """Subtract arg from value."""
    try:
        return float(value) - float(arg)
    except (ValueError, TypeError):
        return 0


@register.filter
def divide(value, arg):
    """Divide value by arg."""
    try:
        return float(value) / float(arg)
    except (ValueError, TypeError, ZeroDivisionError):
        return 0


@register.filter
def as_percentage_width(value):
    """Return a CSS width percentage."""
    try:
        v = float(value)
        if v <= 1:
            v = v * 100
        return f"{min(v, 100):.0f}%"
    except (ValueError, TypeError):
        return "0%"


@register.filter
def metric_color(value):
    """Return a color class based on metric value (0-1 scale)."""
    try:
        v = float(value)
        if v >= 0.9:
            return "success"
        if v >= 0.7:
            return "primary"
        if v >= 0.5:
            return "warning"
        return "danger"
    except (ValueError, TypeError):
        return "secondary"


@register.filter
def truncate_float(value, places=4):
    """Truncate a float to N decimal places."""
    try:
        return f"{float(value):.{int(places)}f}"
    except (ValueError, TypeError):
        return value
