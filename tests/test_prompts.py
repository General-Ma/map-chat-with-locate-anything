from locate_chat.prompts import plan_prompt


def test_natural_where_question_uses_grounding_template():
    plan = plan_prompt("Where and what are buildings?")
    assert plan.model_prompt == (
        "Locate all the instances that match the following description: buildings."
    )
    assert plan.spatial is True
    assert plan.explicit_spatial_command is False


def test_explicit_locate_command_prefers_hybrid_auto_path():
    plan = plan_prompt("Locate all buildings.")
    assert plan.model_prompt.endswith("description: buildings.")
    assert plan.explicit_spatial_command is True


def test_general_question_is_preserved():
    plan = plan_prompt("Describe the visible land cover.")
    assert plan.model_prompt == "Describe the visible land cover."
    assert plan.spatial is False
