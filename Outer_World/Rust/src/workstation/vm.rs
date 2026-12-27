//! The workdesk VM — the domain's state machine.
//!
//! Mirror: `Outer_World.Python.workstation.vm`. The workdesk is a
//! libvirt domain (Windows 11) she reaches through `virsh`, QMP,
//! and a VNC framebuffer. What is mathematical here is the state
//! discipline: which states permit which acts, and how a raw
//! `domstate` string parses into them.

/// The domain she keeps — `GENESIS_VM_DOMAIN`, default `windows11`.
pub const DEFAULT_DOMAIN: &str = "windows11";

/// Parsed domain state, from `virsh domstate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DomainState {
    Running,
    Paused,
    ShutOff,
    Crashed,
    Pmsuspended,
    /// Any state the parser doesn't know — treated as not-running
    /// but reported verbatim.
    Other,
}

impl DomainState {
    /// Parse the first line of `virsh domstate` output.
    pub fn parse(domstate: &str) -> Self {
        match domstate.trim() {
            "running" => Self::Running,
            "paused" => Self::Paused,
            "shut off" => Self::ShutOff,
            "crashed" => Self::Crashed,
            "pmsuspended" => Self::Pmsuspended,
            _ => Self::Other,
        }
    }

    /// Whether hands and eyes may act — mirrors `_require_running`:
    /// only `running` permits screenshot, input, and shutdown.
    pub fn is_running(self) -> bool {
        self == Self::Running
    }

    /// Whether `start` is meaningful — anything but already running.
    pub fn can_start(self) -> bool {
        !self.is_running()
    }

    /// The refusal message `_require_running` would return, or None.
    pub fn require_running_problem(self, domain: &str) -> Option<String> {
        if self.is_running() {
            None
        } else {
            Some(format!("{domain} is {}", self.label()))
        }
    }

    /// The display name, matching `virsh`'s vocabulary.
    pub fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::ShutOff => "shut off",
            Self::Crashed => "crashed",
            Self::Pmsuspended => "pmsuspended",
            Self::Other => "in an unknown state",
        }
    }
}

/// What `vm.status` reports — the one-line-per-fact shape.
#[derive(Debug)]
pub struct VmStatus {
    pub reachable: bool,
    pub state: Option<DomainState>,
    pub raw_state: String,
    /// (address, interface, lease) rows from `domifaddr`.
    pub addresses: Vec<(String, String)>,
    /// `host:port` when a VNC graphics element answers.
    pub vnc: Option<(String, u16)>,
}

impl VmStatus {
    /// Render like the Python tool's status string.
    pub fn render(&self, domain: &str) -> String {
        if !self.reachable {
            return "cannot reach libvirt".to_string();
        }
        let Some(state) = self.state else {
            return format!("domain {domain}: {}", self.raw_state);
        };
        if !state.is_running() {
            return format!("domain {domain}: {}", state.label());
        }
        let mut lines = vec![format!("domain {domain}: running")];
        for (addr, iface) in &self.addresses {
            lines.push(format!("address: {addr} ({iface}, lease)"));
        }
        if let Some((host, port)) = &self.vnc {
            lines.push(format!("screen channel: vnc {host}:{port}"));
        }
        lines.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_virsh_states() {
        assert_eq!(DomainState::parse("running\n"), DomainState::Running);
        assert_eq!(DomainState::parse("shut off"), DomainState::ShutOff);
        assert_eq!(DomainState::parse("paused"), DomainState::Paused);
        assert_eq!(DomainState::parse("something new"), DomainState::Other);
    }

    #[test]
    fn only_running_allows_hands() {
        assert!(DomainState::Running.is_running());
        assert!(
            DomainState::Paused
                .require_running_problem("windows11")
                .is_some()
        );
        assert!(DomainState::ShutOff.can_start());
        assert!(!DomainState::Running.can_start());
    }

    #[test]
    fn status_render_matches_tool_shape() {
        let st = VmStatus {
            reachable: true,
            state: Some(DomainState::Running),
            raw_state: "running".into(),
            addresses: vec![("192.168.1.10".into(), "vnet0".into())],
            vnc: Some(("127.0.0.1".into(), 5900)),
        };
        let text = st.render("windows11");
        assert!(text.contains("domain windows11: running"));
        assert!(text.contains("address: 192.168.1.10 (vnet0, lease)"));
        assert!(text.contains("screen channel: vnc 127.0.0.1:5900"));
    }
}
