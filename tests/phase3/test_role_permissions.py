"""Role tools enforce both method permissions and resource ownership."""

from quakecoord.agents.base import AgentRole
from quakecoord.simulator.environment import EarthquakeEnv
from quakecoord.tools.role_gateway import ROLE_TOOL_PERMISSIONS, RoleToolRouter


def test_role_tool_sets_are_distinct_and_coordinator_has_no_simulator_tools(scenario):
    router = RoleToolRouter(EarthquakeEnv(scenario=scenario).snapshot())
    advertised = {role: set(router.bind(role).allowed_tools) for role in AgentRole}
    assert advertised == {role: set(names) for role, names in ROLE_TOOL_PERMISSIONS.items()}
    assert advertised[AgentRole.COORDINATOR] == set()
    assert len(set().union(*advertised.values())) >= 12
    assert advertised[AgentRole.RESCUE].isdisjoint(advertised[AgentRole.MEDICAL])
    assert advertised[AgentRole.TRAFFIC].isdisjoint(advertised[AgentRole.LOGISTICS])


def test_cross_role_tool_calls_are_denied_before_argument_or_state_access(scenario):
    router = RoleToolRouter(EarthquakeEnv(scenario=scenario).snapshot())
    assert router.bind(AgentRole.MEDICAL).call("find_route", {}).code == "permission_denied"
    assert (
        router.bind(AgentRole.TRAFFIC).call("get_patient_status", {"incident_id": "I"}).code
        == "permission_denied"
    )
    assert (
        router.bind(AgentRole.COORDINATOR).call("inspect_building", {"incident_id": "I"}).code
        == "permission_denied"
    )


def test_medical_cannot_allocate_a_rescue_resource(scenario):
    router = RoleToolRouter(EarthquakeEnv(scenario=scenario).snapshot())
    result = router.bind(AgentRole.MEDICAL).call(
        "transfer_patient",
        {
            "incident_id": "I",
            "resource_id": "R",
            "hospital_id": "H",
            "patients": 1,
            "pickup_offer_id": "missing",
            "delivery_offer_id": "missing",
        },
    )
    assert not result.ok and result.code == "resource_permission_denied"
    assert router.actions() == []


def test_rescue_cannot_use_logistics_resource_without_a_grant(scenario):
    router = RoleToolRouter(EarthquakeEnv(scenario=scenario).snapshot())
    result = router.bind(AgentRole.RESCUE).call(
        "assign_rescue_team",
        {
            "incident_id": "I",
            "rescue_team_ids": ["R", "E"],
            "support_grant_ids": [],
            "route_offer_ids": ["missing"],
        },
    )
    assert not result.ok and result.code == "resource_permission_denied"
    assert router.actions() == []
