#include "duckdb/optimizer/relation_statistics/residual_filter_selectivity.hpp"

#include "duckdb/common/limits.hpp"
#include "duckdb/common/map.hpp"
#include "duckdb/optimizer/relation_statistics/relation_statistics_helper.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"

namespace duckdb {

struct ResidualFilterEstimator::ExpressionEstimate {
	CardinalityValue selectivity = 1;
	//! Proved logically unsatisfiable, independently of statistical domain estimates.
	bool proven_empty = false;
	//! Part of the predicate is unsupported and falls back to DEFAULT_SELECTIVITY.
	bool has_fallback = false;
	//! Canonical columns whose domains bound the selectivity.
	column_binding_set_t evidence_columns;
	//! The relation of a single-relation estimate, used to floor correlated same-relation products.
	optional_idx relation_idx;

	static ExpressionEstimate Empty() {
		ExpressionEstimate result;
		result.selectivity = 0;
		result.proven_empty = true;
		return result;
	}
	static ExpressionEstimate NonSelective() {
		return ExpressionEstimate();
	}
	static ExpressionEstimate Unknown() {
		ExpressionEstimate result;
		result.has_fallback = true;
		return result;
	}

	bool HasEvidence() const {
		return !evidence_columns.empty();
	}
	CardinalityValue Effective() const {
		auto default_selectivity = CardinalityValue(RelationStatisticsHelper::DEFAULT_SELECTIVITY);
		return has_fallback ? selectivity * default_selectivity : selectivity;
	}
};

namespace {

bool TryGetBooleanConstant(const Expression &expr, bool &result) {
	if (expr.GetExpressionClass() != ExpressionClass::BOUND_CONSTANT) {
		return false;
	}
	auto type_id = expr.GetReturnType().id();
	if (type_id != LogicalTypeId::BOOLEAN && type_id != LogicalTypeId::SQLNULL) {
		return false;
	}
	auto &val = expr.Cast<BoundConstantExpression>().GetValue();
	result = !val.IsNull() && BooleanValue::Get(val);
	return true;
}

bool IsConjunction(const Expression &expr, ExpressionType type) {
	return expr.GetExpressionType() == type && expr.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION;
}

bool IsLocalColumnRef(const Expression &expr) {
	return expr.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF &&
	       expr.Cast<BoundColumnRefExpression>().Depth() == 0;
}

vector<reference<const Expression>> FlattenConjunction(const Expression &expr, ExpressionType type) {
	vector<reference<const Expression>> result;
	vector<reference<const Expression>> stack {expr};
	while (!stack.empty()) {
		auto &current = stack.back().get();
		stack.pop_back();
		if (!IsConjunction(current, type)) {
			result.push_back(current);
			continue;
		}
		auto &children = current.Cast<BoundConjunctionExpression>().GetChildren();
		for (idx_t i = children.size(); i > 0; i--) {
			stack.push_back(*children[i - 1]);
		}
	}
	return result;
}

} // namespace

ResidualFilterEstimator::ResidualFilterEstimator(const vector<RelationStats> &relations,
                                                 const column_binding_map_t<ColumnBinding> &equivalence_roots) {
	for (idx_t i = 0; i < relations.size(); i++) {
		auto &stats = relations[i];
		auto cardinality = stats.GetCardinality();
		relation_cardinalities.push_back(cardinality);
		if (cardinality.IsZero()) {
			continue;
		}
		for (idx_t col_idx = 0; col_idx < stats.columns.size(); col_idx++) {
			auto &col = stats.columns[col_idx];
			// Equality bounds can shrink the current domain, so reliability comes from the total domain.
			auto source = col.total_domain.source;
			if (source != DistinctCountSource::HLL && source != DistinctCountSource::EXACT) {
				continue;
			}
			auto domain = MinValue(cardinality, col.current_domain.distinct_count);
			if (domain.IsZero()) {
				continue;
			}
			auto normalized = ColumnBinding(TableIndex(i), ProjectionIndex(col_idx));
			auto eq_entry = equivalence_roots.find(normalized);
			auto canonical = eq_entry != equivalence_roots.end() ? eq_entry->second : normalized;
			domains.emplace(col.binding, ColumnDomain {i, domain, canonical});
		}
	}
}

ResidualFilterEstimator::ExpressionEstimate ResidualFilterEstimator::EstimateExpression(const Expression &expr,
                                                                                        idx_t depth) const {
	static constexpr idx_t MAX_RESIDUAL_DEPTH = 32;
	if (depth >= MAX_RESIDUAL_DEPTH) {
		return ExpressionEstimate::Unknown();
	}
	bool constant_value;
	if (TryGetBooleanConstant(expr, constant_value)) {
		return constant_value ? ExpressionEstimate::NonSelective() : ExpressionEstimate::Empty();
	}
	if (IsConjunction(expr, ExpressionType::CONJUNCTION_AND)) {
		auto conjuncts = FlattenConjunction(expr, ExpressionType::CONJUNCTION_AND);
		// Single-column conjuncts keep the most selective estimate per column; others multiply directly.
		column_binding_map_t<idx_t> column_estimate_indices;
		vector<pair<ColumnBinding, ExpressionEstimate>> column_estimates;
		map<idx_t, CardinalityValue> relation_selectivities;
		ExpressionEstimate result;
		bool has_overlap = false;
		bool has_multi_relation = false;
		for (auto &conjunct : conjuncts) {
			auto sub = EstimateExpression(conjunct.get(), depth + 1);
			if (sub.proven_empty) {
				return ExpressionEstimate::Empty();
			}
			result.has_fallback |= sub.has_fallback;
			if (!sub.HasEvidence()) {
				continue;
			}
			if (!sub.has_fallback && sub.evidence_columns.size() == 1) {
				auto col = *sub.evidence_columns.begin();
				auto entry = column_estimate_indices.emplace(col, column_estimates.size());
				if (entry.second) {
					column_estimates.emplace_back(col, std::move(sub));
				} else if (sub.selectivity < column_estimates[entry.first->second].second.selectivity) {
					column_estimates[entry.first->second].second = std::move(sub);
				}
				continue;
			}
			for (auto &col : sub.evidence_columns) {
				has_overlap |= !result.evidence_columns.insert(col).second;
			}
			if (sub.relation_idx.IsValid()) {
				relation_selectivities.emplace(sub.relation_idx.GetIndex(), CardinalityValue(1)).first->second *=
				    sub.selectivity;
			} else {
				has_multi_relation = true;
				result.selectivity *= sub.selectivity;
			}
		}
		for (auto &entry : column_estimates) {
			has_overlap |= result.evidence_columns.count(entry.first) > 0;
		}
		if (has_overlap) {
			return ExpressionEstimate::Unknown();
		}
		// Bound same-relation column products by 1 / cardinality to limit correlated underestimation.
		for (auto &entry : column_estimates) {
			auto &sub = entry.second;
			if (sub.relation_idx.IsValid()) {
				relation_selectivities.emplace(sub.relation_idx.GetIndex(), CardinalityValue(1)).first->second *=
				    sub.selectivity;
			} else {
				has_multi_relation = true;
				result.selectivity *= sub.selectivity;
			}
			result.evidence_columns.insert(entry.first);
		}
		for (auto &entry : relation_selectivities) {
			auto cardinality = relation_cardinalities[entry.first];
			auto floor = cardinality <= 1 ? CardinalityValue(1) : CardinalityValue(1) / cardinality;
			result.selectivity *= MaxValue(entry.second, floor);
		}
		if (!result.has_fallback && !has_multi_relation && relation_selectivities.size() == 1) {
			result.relation_idx = relation_selectivities.begin()->first;
		}
		return result;
	}
	if (IsConjunction(expr, ExpressionType::CONJUNCTION_OR)) {
		auto disjuncts = FlattenConjunction(expr, ExpressionType::CONJUNCTION_OR);
		// Union bound over the disjuncts that can still be true.
		ExpressionEstimate result;
		result.selectivity = 0;
		bool has_unsupported = false;
		for (auto &disjunct : disjuncts) {
			auto sub = EstimateExpression(disjunct.get(), depth + 1);
			if (sub.proven_empty) {
				continue;
			}
			if (!sub.HasEvidence()) {
				if (!sub.has_fallback) {
					return ExpressionEstimate::NonSelective();
				}
				has_unsupported = true;
				continue;
			}
			if (!result.HasEvidence()) {
				result.relation_idx = sub.relation_idx;
			} else if (result.relation_idx != sub.relation_idx) {
				result.relation_idx = optional_idx();
			}
			result.selectivity += sub.Effective();
			result.evidence_columns.insert(sub.evidence_columns.begin(), sub.evidence_columns.end());
		}
		if (has_unsupported) {
			return ExpressionEstimate::Unknown();
		}
		if (!result.HasEvidence()) {
			return ExpressionEstimate::Empty();
		}
		if (result.selectivity >= 1) {
			return ExpressionEstimate::NonSelective();
		}
		return result;
	}
	if (expr.GetExpressionType() == ExpressionType::OPERATOR_IS_NOT_NULL &&
	    expr.GetExpressionClass() == ExpressionClass::BOUND_OPERATOR) {
		auto &children = expr.Cast<BoundOperatorExpression>().GetChildren();
		return children.size() == 1 && IsLocalColumnRef(*children[0]) ? ExpressionEstimate::NonSelective()
		                                                              : ExpressionEstimate::Unknown();
	}
	if (BoundComparisonExpression::IsComparison(expr)) {
		auto &comparison = expr.Cast<BoundFunctionExpression>();
		auto type = comparison.GetExpressionType();
		auto &left = BoundComparisonExpression::Left(comparison);
		auto &right = BoundComparisonExpression::Right(comparison);
		optional_ptr<const Expression> constant;
		if (IsLocalColumnRef(left) && right.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
			constant = right;
		} else if (IsLocalColumnRef(right) && left.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
			constant = left;
		}
		if (constant) {
			auto is_null = constant->Cast<BoundConstantExpression>().GetValue().IsNull();
			if (type == ExpressionType::COMPARE_DISTINCT_FROM ||
			    (!is_null && type == ExpressionType::COMPARE_NOTEQUAL)) {
				return ExpressionEstimate::NonSelective();
			}
			if (is_null) {
				// Null-intolerant comparisons against NULL never evaluate to TRUE.
				return type == ExpressionType::COMPARE_NOT_DISTINCT_FROM ? ExpressionEstimate::Unknown()
				                                                         : ExpressionEstimate::Empty();
			}
		}
	}
	auto direct = RelationStatisticsHelper::EstimateDirectFilterDomain(expr, NumericLimits<idx_t>::Maximum());
	if (!direct) {
		return ExpressionEstimate::Unknown();
	}
	if (direct->bound == 0) {
		return ExpressionEstimate::Empty();
	}
	auto entry = domains.find(direct->binding);
	if (entry == domains.end()) {
		return ExpressionEstimate::Unknown();
	}
	auto &info = entry->second;
	CardinalityValue bound_value(direct->bound);
	if (bound_value >= info.domain) {
		return ExpressionEstimate::NonSelective();
	}
	ExpressionEstimate result;
	result.selectivity = bound_value / info.domain;
	result.evidence_columns.insert(info.canonical_binding);
	result.relation_idx = info.relation_idx;
	return result;
}

vector<ResidualFilterEstimate>
ResidualFilterEstimator::EstimateBatch(const vector<reference<const Expression>> &expressions) const {
	const CardinalityValue default_selectivity(RelationStatisticsHelper::DEFAULT_SELECTIVITY);
	vector<ExpressionEstimate> estimates;
	column_binding_map_t<idx_t> evidence_counts;
	for (auto &expr : expressions) {
		estimates.push_back(EstimateExpression(expr.get(), 0));
		for (auto &col : estimates.back().evidence_columns) {
			evidence_counts[col]++;
		}
	}
	vector<ResidualFilterEstimate> results(expressions.size(), ResidualFilterEstimate {default_selectivity, false});
	for (idx_t i = 0; i < expressions.size(); i++) {
		auto &est = estimates[i];
		if (est.proven_empty) {
			results[i] = {CardinalityValue(0), true};
			continue;
		}
		bool constant_value;
		if (TryGetBooleanConstant(expressions[i].get(), constant_value)) {
			results[i].selectivity = 1;
			continue;
		}
		bool has_overlap = false;
		for (auto &col : est.evidence_columns) {
			has_overlap |= evidence_counts[col] > 1;
		}
		if (est.HasEvidence() && !has_overlap) {
			results[i].selectivity = MinValue(default_selectivity, est.Effective());
		}
	}
	return results;
}

} // namespace duckdb
