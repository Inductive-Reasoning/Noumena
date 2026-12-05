// Copyright (c) 2026 T. C. Raymond
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <optional>
#include <stdexcept>
#include <utility>
#include <filesystem>
#include "enums.hpp"      // PhysicsType, GeometryType
#include "constants.hpp"  // Constants::DEFAULT_SOLVER_*

// What computation a scenario performs.
//   Field          - one solve with the scenario's excitations; save its fields.
//   CouplingMatrix - one solve per terminal, that terminal driven by a unit
//                    excitation and every other at zero, to assemble a C
//                    (electrostatic), L (magnetostatic) or R and L
//                    (magnetoquasistatic) matrix at the scenario's frequency.
enum class AnalysisType { Field, CouplingMatrix };

// AnalysisType -> its JSON string ("scenarios[].analysis_type"), also written
// to the HDF5 scenario groups.
inline const char* ToString(AnalysisType a) {
	return a == AnalysisType::CouplingMatrix ? "coupling_matrix" : "field";
}

// The across/through quantity a terminal imposes. Room to grow: Charge, Flux.
enum class Quantity { Voltage, Current };

// How the assembled linear system is solved.
//   Iterative - preconditioned Krylov (PCG/FGMRES). Lowest memory; cost scales
//               with the preconditioner's convergence rate.
//   Direct    - sparse factorization. Costs more memory, but a CouplingMatrix
//               run amortizes one factorization over every terminal's RHS and
//               its accuracy does not depend on a residual tolerance.
enum class LinearSolverType { Iterative, Direct };

enum class ConductorType { Massive, Stranded };

enum class RegionCurrentConstraint { None, Open };

enum class BoundaryConditionType { Dirichlet, Neumann, Robin };

// A name bound to a set of mesh attribute ids of one entity dimension.
//
// Dim is the topological dimension of the entities the ids refer to: 1 for
// curves, 2 for surfaces, 3 for volumes. This is the mesher's own notion, not
// a role: Gmsh numbers physical groups independently per dimension, so the
// same id may name both a curve and a surface in one model, and MFEM preserves
// that split as bdr_attributes vs. attributes. An id alone is therefore
// ambiguous and the group must state which dimension it means.
//
// Whether a group is a boundary or a domain is DERIVED by comparing Dim to the
// mesh dimension; it is not prescribed. See IsBoundary()/IsDomain() below.
struct EntityGroup {
	int Dim = 0;                    // 1 = curve, 2 = surface, 3 = volume
	std::vector<int> AttributeIds;  // ids within the namespace selected by Dim

	// Entities of the mesh's own dimension carry the PDE and a material.
	bool IsDomain(int mesh_dim) const { return Dim == mesh_dim; }

	// Codimension-one entities bound the solved region.
	bool IsBoundary(int mesh_dim) const { return Dim == mesh_dim - 1; }
};

struct Region {
	std::string EntityGroupName;   // mesh domain (element) group name (validated)
	std::string MaterialName;      // must match a ProblemConfig::Materials key (validated)
	RegionCurrentConstraint CurrentConstraint = RegionCurrentConstraint::None;
};

// The path current follows through a 3D conductor ("terminals[].direction").
//
// A 2D model needs no such data: its current is out of plane (planar) or
// azimuthal (axisymmetric) by construction. In 3D the current density has to
// follow the conductor's shape, so its direction field is given here and
// resolved by conductor_path.hpp: J = (I / A_cs) t for a stranded conductor
// (t the unit direction, A_cs its cross-section), J = sigma E for a massive one.
//
//   Azimuthal  - current circulates about the axis through Origin along Axis,
//                by the right-hand rule (positive current makes flux along
//                +Axis inside the loop). For conductors of revolution; no mesh
//                features needed.
//   Electrodes - an open conductor: current enters through the Input boundary
//                group and leaves through Output, both on n x A = 0 walls.
//   Cut        - a closed loop of any shape: current crosses the internal
//                boundary group Cut in the direction of Normal.
struct CurrentDirection {
	enum class Kind { Azimuthal, Electrodes, Cut };
	Kind Type = Kind::Azimuthal;
	std::array<double, 3> Origin{ 0.0, 0.0, 0.0 };
	std::array<double, 3> Axis{ 0.0, 0.0, 1.0 };    // need not be normalized
	std::string Input, Output;                      // Electrodes: group names
	std::string Cut;                                // Cut: group name
	std::array<double, 3> Normal{ 0.0, 0.0, 0.0 };  // Cut: current direction
};

// A driven/measured excitation site. Single primitive for both physics
//   DriveQuantity == Voltage -> AttributeIds are BOUNDARY attrs (essential BC)
//   DriveQuantity == Current -> AttributeIds are DOMAIN   attrs (RHS source)
struct Terminal {
    Quantity DriveQuantity = Quantity::Voltage;
    ConductorType Conductor = ConductorType::Massive;
	std::string EntityGroupName;   // mesh boundary (essential BC) or domain (RHS source) group name (validated)
	std::optional<CurrentDirection> Direction;  // 3D magnetic current terminals only (validated)
	// Stranded magnetic terminals only (validated): the winding's turns. Its
	// excitation is the current in each turn, so the source is Turns times
	// that current, and its flux linkage and coupling entries are the
	// winding's. It need not be an integer: N only scales the source and the
	// flux linkage, so an effective (e.g. averaged) turn count is fine.
	double Turns = 1.0;
};

// One scenario's setting of one terminal.
//
// PHASOR CONVENTION: for time-harmonic (MQS) runs, Value is the PEAK amplitude
// of the phasor Value * exp(j Phase), not RMS, with time dependence
// exp(j omega t); static runs take Phase = 0 (validated). Nothing converts or
// validates the amplitude -- it is carried unscaled into the RHS, so the
// solved port voltages, the extracted coupling matrix (R = Re(V/I)), and the
// 1/2 in the time-averaged loss density all inherit it. Prescribing an RMS value (e.g. a nameplate current) is silently
// accepted and under-reports loss by 2x. See MqsLossDensityCoefficient.
struct Excitation {
	std::string TerminalName;   // must match a Terminal::Name (validated)
	double Value = 0.0;         // volts (Voltage terminal) | amps (Current terminal);
								// peak amplitude, not RMS (see above)
	double Phase = 0.0;         // degrees
};

struct Material {
	double Conductivity    = 0.0;   // sigma  [S/m]
	double RelPermittivity = 1.0;   // epsilon_r (vacuum default)
	double RelPermeability = 1.0;   // mu_r     (vacuum default)
};

// A prescribed boundary condition. For Neumann data, Value is the prescribed
// outward natural flux n.material_flux; zero is the implicit natural condition.
// Robin metadata is retained for forward compatibility but is not yet assembled.
// Terminals and magnetic axis regularity are modeled separately.
struct BoundaryCondition {
	BoundaryConditionType Type;
	std::string EntityGroupName;     // mesh boundary group name (validated)
	double Value = 0.0;
	double RobinCoeff = 0.0;         // Reserved: natural_flux + RobinCoeff*u = Value

	BoundaryCondition(BoundaryConditionType t, const std::string& g,
					  double v, double rc = 0.0)
		: Type(t), EntityGroupName(g), Value(v), RobinCoeff(rc) {}
};

// A parameter point and what to compute there. A field scenario prescribes
// per-terminal excitations; a terminal omitted from Excitations defaults to
// zero of its quantity (grounded for Voltage, open for Current). A coupling
// scenario drives the terminals itself and has no excitations.
struct Scenario {
	::AnalysisType AnalysisType = ::AnalysisType::Field;
	double Frequency = 0.0; // Hz; required and positive for MQS, ignored by ES/MS
	std::vector<Excitation> Excitations;
	bool ExportFields = false; // coupling only: also export each terminal's solve
};

// Adaptive mesh refinement (AMR) controls. Parsed from the optional
// "simulation.amr" block. When Enabled is false (the default, and the case when
// the block is absent) the solver performs the legacy single solve and emits
// byte-identical output to the pre-AMR release.
struct AmrSettings {
	bool   Enabled       = false;    // Master switch.
	int    MaxIterations = 5;        // Max refine -> re-solve iterations.
	long   MaxDofs       = 2000000;  // Stop once global DOFs exceed this (<=0 disables).
	double ErrorFraction = 0.7;      // Bulk (Dorfler) marking fraction in (0, 1].
	double ErrorTolerance = 0.0;     // Absolute stop threshold on global error (<=0 ignores).
	bool   Conforming    = true;     // Require conforming output (always true for now).
};

struct GmshOutputSettings {
	std::filesystem::path Directory;
	std::string Version = "2.2";
};

// A named set of points at which every exported field is sampled, per
// scenario. Coordinates have the mesh's space dimension. A probe restricted to
// a domain entity group locates its points only in that group's elements, so
// a point on a material interface is sampled from the chosen side.
struct Probe {
	std::string Name;
	std::vector<std::vector<double>> Points;
	std::string EntityGroupName;  // empty: any element
};

struct OutputSettings {
	std::filesystem::path Directory = "results";
	std::optional<std::filesystem::path> ParaviewDirectory;
	std::optional<GmshOutputSettings> Gmsh;
	std::optional<std::filesystem::path> Hdf5File;
	std::filesystem::path ProbeDirectory;  // CSV files; beneath Directory
	std::vector<Probe> Probes;
};

struct ProblemConfig {
	int Order = 1;
	::PhysicsType  PhysicsType  = ::PhysicsType::Electrostatics;
	::GeometryType GeometryType = ::GeometryType::Planar;

	double SolverTolerance  = Constants::DEFAULT_SOLVER_TOLERANCE;
	int    SolverMaxIter    = Constants::DEFAULT_SOLVER_MAX_ITER;
	int    SolverPrintLevel = Constants::DEFAULT_SOLVER_PRINT_LEVEL;
	::LinearSolverType LinearSolver = ::LinearSolverType::Direct;

	std::string MeshPath;
	OutputSettings Output;
	AmrSettings Amr;               // Adaptive mesh refinement controls (disabled by default)
	// Entity groups keyed by (name, dim): a domain and a boundary may share a
	// name, as they may in the mesh formats (Gmsh names physical groups per
	// dimension). Every reference knows which role it needs, so look groups
	// up with DomainGroup() or BoundaryGroup().
	std::map<std::pair<std::string, int>, EntityGroup> EntityGroups;
	std::vector<Region> Regions;
	std::map<std::string, Material> Materials;
	std::map<std::string, Terminal> Terminals;
	std::vector<BoundaryCondition> BoundaryConditions;
	std::vector<std::pair<std::string, Scenario>> Scenarios;

	// Whether any scenario assembles a coupling matrix.
	bool HasCouplingScenario() const {
		for (const auto& [name, scenario] : Scenarios) {
			if (scenario.AnalysisType == ::AnalysisType::CouplingMatrix) return true;
		}
		return false;
	}

	// The mesh dimension geometry_type implies (validated against the mesh).
	int MeshDimension() const { return GeometryType == ::GeometryType::Cartesian3D ? 3 : 2; }

	// The domain or boundary group of a name, or nullptr.
	const EntityGroup* FindDomainGroup(const std::string& name) const { return Find(name, MeshDimension()); }
	const EntityGroup* FindBoundaryGroup(const std::string& name) const { return Find(name, MeshDimension() - 1); }

	// The domain or boundary group of a name; throws if there is none.
	const EntityGroup& DomainGroup(const std::string& name) const {
		return Get(name, MeshDimension(), "domain");
	}
	const EntityGroup& BoundaryGroup(const std::string& name) const {
		return Get(name, MeshDimension() - 1, "boundary");
	}

private:
	const EntityGroup* Find(const std::string& name, int dim) const {
		const auto entry = EntityGroups.find({name, dim});
		return entry == EntityGroups.end() ? nullptr : &entry->second;
	}
	const EntityGroup& Get(const std::string& name, int dim, const char* role) const {
		const EntityGroup* group = Find(name, dim);
		if (!group) {
			throw std::runtime_error(std::string("No ") + role + " entity group '" + name + "'");
		}
		return *group;
	}
};