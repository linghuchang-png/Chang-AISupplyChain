#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
优化算法模块

提供基于价格和交货期预测的优化功能，包括最优采购时机、成本最小化、多目标优化等。
使用线性规划、遗传算法等优化方法。
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime, timedelta
import pulp
from scipy.optimize import minimize, differential_evolution
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Tuple, Union, Optional, Callable

# 获取日志记录器
logger = logging.getLogger(__name__)


def find_optimal_purchase_time(
    price_forecast: pd.DataFrame,
    delivery_forecast: pd.DataFrame,
    date_column: str = "日期",
    price_column: str = "价格",
    delivery_column: str = "交货期",
    target_date: Optional[datetime] = None,
    max_delay: int = 0,
    price_weight: float = 0.5,
    delivery_weight: float = 0.5
) -> Dict:
    """
    找出最优采购时机
    
    考虑预测的价格和交货期，找出平衡价格和交货期的最优采购日期。
    
    参数:
        price_forecast: pandas.DataFrame, 价格预测数据，包含日期和价格列
        delivery_forecast: pandas.DataFrame, 交货期预测数据，包含日期和交货期列
        date_column: str, 日期列名称
        price_column: str, 价格列名称
        delivery_column: str, 交货期列名称
        target_date: datetime, 目标日期，如果为None则不考虑交货时间约束
        max_delay: int, 允许的最大延迟天数（对于target_date）
        price_weight: float, 价格在优化中的权重 (0-1)
        delivery_weight: float, 交货期在优化中的权重 (0-1)
        
    返回:
        dict: 包含最优解信息（日期、价格、交货期、权衡分数等）
    """
    try:
        # 验证输入数据
        if price_forecast is None or delivery_forecast is None:
            logger.error("预测数据不能为空")
            return {"error": "预测数据不能为空"}
        
        if price_forecast.empty or delivery_forecast.empty:
            logger.error("预测数据不能为空")
            return {"error": "预测数据不能为空"}
        
        # 确保日期列存在
        if date_column not in price_forecast.columns or date_column not in delivery_forecast.columns:
            logger.error(f"日期列 '{date_column}' 不存在")
            return {"error": f"日期列 '{date_column}' 不存在"}
        
        # 确保价格列和交货期列存在
        if price_column not in price_forecast.columns:
            logger.error(f"价格列 '{price_column}' 不存在")
            return {"error": f"价格列 '{price_column}' 不存在"}
        
        if delivery_column not in delivery_forecast.columns:
            logger.error(f"交货期列 '{delivery_column}' 不存在")
            return {"error": f"交货期列 '{delivery_column}' 不存在"}
        
        # 确保日期列是日期时间类型
        if not pd.api.types.is_datetime64_dtype(price_forecast[date_column]):
            try:
                price_forecast[date_column] = pd.to_datetime(price_forecast[date_column])
            except:
                logger.error("价格预测中的日期列无法转换为日期时间类型")
                return {"error": "价格预测中的日期列无法转换为日期时间类型"}
        
        if not pd.api.types.is_datetime64_dtype(delivery_forecast[date_column]):
            try:
                delivery_forecast[date_column] = pd.to_datetime(delivery_forecast[date_column])
            except:
                logger.error("交货期预测中的日期列无法转换为日期时间类型")
                return {"error": "交货期预测中的日期列无法转换为日期时间类型"}
        
        # 合并价格和交货期预测数据
        merged_data = pd.merge(
            price_forecast[[date_column, price_column]], 
            delivery_forecast[[date_column, delivery_column]], 
            on=date_column, 
            how='inner'
        )
        
        if merged_data.empty:
            logger.error("价格和交货期预测没有共同的日期")
            return {"error": "价格和交货期预测没有共同的日期"}
        
        # 排序数据
        merged_data = merged_data.sort_values(by=date_column)
        
        # 提取价格和交货期
        prices = merged_data[price_column].values
        delivery_times = merged_data[delivery_column].values
        dates = merged_data[date_column].values
        
        # 归一化价格和交货期（使较小值更优）
        normalized_prices = (prices - np.min(prices)) / (np.max(prices) - np.min(prices)) if np.max(prices) > np.min(prices) else np.zeros_like(prices)
        normalized_delivery = (delivery_times - np.min(delivery_times)) / (np.max(delivery_times) - np.min(delivery_times)) if np.max(delivery_times) > np.min(delivery_times) else np.zeros_like(delivery_times)
        
        # 计算加权得分（较小值更优）
        scores = price_weight * normalized_prices + delivery_weight * normalized_delivery
        
        # 如果没有目标日期，直接选择得分最低的日期
        if target_date is None:
            best_idx = np.argmin(scores)
            
            return {
                "optimal_date": dates[best_idx],
                "price": prices[best_idx],
                "delivery_time": delivery_times[best_idx],
                "score": scores[best_idx],
                "normalized_price": normalized_prices[best_idx],
                "normalized_delivery": normalized_delivery[best_idx],
                "all_options": [
                    {
                        "date": date,
                        "price": price,
                        "delivery_time": delivery,
                        "score": score,
                        "delivery_date": date + timedelta(days=int(delivery))
                    }
                    for date, price, delivery, score in zip(
                        dates, prices, delivery_times, scores
                    )
                ]
            }
        
        # 如果有目标日期，考虑交货时间约束
        else:
            target_date = pd.to_datetime(target_date)
            delivery_dates = [date + timedelta(days=int(delivery)) for date, delivery in zip(dates, delivery_times)]
            
            # 计算交货日期与目标日期的差异（天数）
            date_diffs = [(delivery_date - target_date).total_seconds() / 86400 for delivery_date in delivery_dates]
            
            # 筛选符合延迟约束的选项
            valid_indices = [i for i, diff in enumerate(date_diffs) if diff <= max_delay]
            
            if not valid_indices:
                logger.warning("没有找到符合交货时间约束的选项")
                return {"error": "没有找到符合交货时间约束的选项"}
            
            # 在符合约束的选项中选择得分最低的
            valid_scores = [scores[i] for i in valid_indices]
            best_valid_idx = valid_indices[np.argmin(valid_scores)]
            
            return {
                "optimal_date": dates[best_valid_idx],
                "price": prices[best_valid_idx],
                "delivery_time": delivery_times[best_valid_idx],
                "delivery_date": dates[best_valid_idx] + timedelta(days=int(delivery_times[best_valid_idx])),
                "target_date": target_date,
                "difference_days": date_diffs[best_valid_idx],
                "score": scores[best_valid_idx],
                "normalized_price": normalized_prices[best_valid_idx],
                "normalized_delivery": normalized_delivery[best_valid_idx],
                "all_options": [
                    {
                        "date": dates[i],
                        "price": prices[i],
                        "delivery_time": delivery_times[i],
                        "delivery_date": dates[i] + timedelta(days=int(delivery_times[i])),
                        "difference_days": date_diffs[i],
                        "score": scores[i],
                    }
                    for i in valid_indices
                ]
            }
        
    except Exception as e:
        logger.exception(f"找出最优采购时机时出错: {str(e)}")
        return {"error": f"找出最优采购时机时出错: {str(e)}"}


def optimize_purchase_schedule(
    price_forecast: pd.DataFrame,
    delivery_forecast: pd.DataFrame,
    demand: List[Tuple[datetime, float]],
    inventory_cost: float = 0.01,
    initial_inventory: float = 0.0,
    max_inventory: Optional[float] = None,
    date_column: str = "日期",
    price_column: str = "价格",
    delivery_column: str = "交货期"
) -> Dict:
    """
    优化采购计划
    
    基于价格和交货期预测，优化满足需求的采购计划。
    考虑库存成本和限制。
    
    参数:
        price_forecast: pandas.DataFrame, 价格预测数据，包含日期和价格列
        delivery_forecast: pandas.DataFrame, 交货期预测数据，包含日期和交货期列
        demand: List[Tuple[datetime, float]], 需求列表，每项为(日期, 需求量)
        inventory_cost: float, 库存持有成本（每单位每天）
        initial_inventory: float, 初始库存
        max_inventory: float, 最大库存限制，如果为None则不限制
        date_column: str, 日期列名称
        price_column: str, 价格列名称
        delivery_column: str, 交货期列名称
        
    返回:
        dict: 采购计划
    """
    try:
        # 验证输入数据
        if price_forecast is None or delivery_forecast is None:
            logger.error("预测数据不能为空")
            return {"error": "预测数据不能为空"}
        
        if not demand:
            logger.error("需求列表不能为空")
            return {"error": "需求列表不能为空"}
        
        # 确保日期是日期时间类型
        price_forecast = price_forecast.copy()
        delivery_forecast = delivery_forecast.copy()
        
        if not pd.api.types.is_datetime64_dtype(price_forecast[date_column]):
            price_forecast[date_column] = pd.to_datetime(price_forecast[date_column])
        
        if not pd.api.types.is_datetime64_dtype(delivery_forecast[date_column]):
            delivery_forecast[date_column] = pd.to_datetime(delivery_forecast[date_column])
        
        # 合并价格和交货期数据
        forecast_data = pd.merge(
            price_forecast[[date_column, price_column]], 
            delivery_forecast[[date_column, delivery_column]], 
            on=date_column, 
            how='inner'
        )
        
        if forecast_data.empty:
            logger.error("价格和交货期预测没有共同的日期")
            return {"error": "价格和交货期预测没有共同的日期"}
        
        # 排序数据
        forecast_data = forecast_data.sort_values(by=date_column)
        
        # 准备需求数据
        demand_dates = [d[0] if isinstance(d[0], datetime) else pd.to_datetime(d[0]) for d in demand]
        demand_quantities = [float(d[1]) for d in demand]
        demand_df = pd.DataFrame({"date": demand_dates, "quantity": demand_quantities})
        demand_df = demand_df.sort_values(by="date")
        
        # 确保需求日期在预测范围内
        if min(demand_dates) < min(forecast_data[date_column]):
            logger.error("需求日期早于预测范围")
            return {"error": "需求日期早于预测范围"}
        
        # 创建线性规划问题
        model = pulp.LpProblem(name="采购优化", sense=pulp.LpMinimize)
        
        # 为每个预测日期创建采购量决策变量
        purchase = {
            date: pulp.LpVariable(name=f"purchase_{date.strftime('%Y%m%d')}", lowBound=0)
            for date in forecast_data[date_column]
        }
        
        # 确定所有相关日期（包括预测日期、需求日期和交货日期）
        delivery_dates = {
            date: date + timedelta(days=int(delivery_time))
            for date, delivery_time in zip(forecast_data[date_column], forecast_data[delivery_column])
        }
        
        all_dates = sorted(list(set(
            list(forecast_data[date_column]) + 
            list(demand_df["date"]) +
            list(delivery_dates.values())
        )))
        
        # 为每个日期创建库存变量
        inventory = {
            date: pulp.LpVariable(name=f"inventory_{date.strftime('%Y%m%d')}", lowBound=0)
            for date in all_dates
        }
        
        # 目标：最小化总成本（采购成本 + 库存持有成本）
        # 采购成本
        purchase_cost = pulp.lpSum([
            purchase[date] * price
            for date, price in zip(forecast_data[date_column], forecast_data[price_column])
        ])
        
        # 库存持有成本
        holding_cost = pulp.lpSum([
            inventory[date] * inventory_cost
            for date in all_dates[:-1]  # 最后一天的库存不计入持有成本
        ])
        
        # 设置目标函数
        model += purchase_cost + holding_cost
        
        # 库存平衡约束
        # 初始日期的库存等于初始库存
        first_date = all_dates[0]
        model += (inventory[first_date] == initial_inventory, f"初始库存_{first_date.strftime('%Y%m%d')}")
        
        # 对于其他日期，库存等于前一日库存加当日到货减当日需求
        for i in range(1, len(all_dates)):
            current_date = all_dates[i]
            prev_date = all_dates[i-1]
            
            # 当日到货量
            arriving_today = pulp.lpSum([
                purchase[purchase_date]
                for purchase_date, delivery_date in delivery_dates.items()
                if delivery_date == current_date
            ])
            
            # 当日需求量
            demand_today = demand_df.loc[demand_df["date"] == current_date, "quantity"].sum() if current_date in demand_df["date"].values else 0
            
            # 库存平衡方程
            model += (
                inventory[current_date] == inventory[prev_date] + arriving_today - demand_today,
                f"库存平衡_{current_date.strftime('%Y%m%d')}"
            )
        
        # 最大库存约束
        if max_inventory is not None:
            for date in all_dates:
                model += (inventory[date] <= max_inventory, f"最大库存_{date.strftime('%Y%m%d')}")
        
        # 确保满足所有需求（不允许缺货）
        for date in demand_df["date"]:
            model += (inventory[date] >= 0, f"无缺货_{date.strftime('%Y%m%d')}")
        
        # 解决问题
        result = model.solve()
        
        if pulp.LpStatus[result] != "Optimal":
            logger.error(f"未找到最优解: {pulp.LpStatus[result]}")
            return {"error": f"未找到最优解: {pulp.LpStatus[result]}"}
        
        # 生成采购计划
        purchase_schedule = []
        for date in forecast_data[date_column]:
            purchase_value = purchase[date].value()
            if purchase_value > 1e-6:  # 仅包含数量大于零的采购
                purchase_schedule.append({
                    "date": date,
                    "quantity": round(purchase_value, 2),
                    "price": float(forecast_data.loc[forecast_data[date_column] == date, price_column].iloc[0]),
                    "delivery_time": int(forecast_data.loc[forecast_data[date_column] == date, delivery_column].iloc[0]),
                    "delivery_date": delivery_dates[date],
                    "cost": round(purchase_value * float(forecast_data.loc[forecast_data[date_column] == date, price_column].iloc[0]), 2)
                })
        
        # 生成库存计划
        inventory_schedule = []
        for date in all_dates:
            inventory_schedule.append({
                "date": date,
                "level": round(inventory[date].value(), 2),
                "holding_cost": round(inventory[date].value() * inventory_cost, 2) if date != all_dates[-1] else 0
            })
        
        # 计算总成本
        total_purchase_cost = sum(item["cost"] for item in purchase_schedule)
        total_holding_cost = sum(item["holding_cost"] for item in inventory_schedule)
        
        return {
            "status": "optimal",
            "purchase_schedule": purchase_schedule,
            "inventory_schedule": inventory_schedule,
            "total_cost": round(total_purchase_cost + total_holding_cost, 2),
            "purchase_cost": round(total_purchase_cost, 2),
            "holding_cost": round(total_holding_cost, 2)
        }
        
    except Exception as e:
        logger.exception(f"优化采购计划时出错: {str(e)}")
        return {"error": f"优化采购计划时出错: {str(e)}"}


def balance_price_delivery_tradeoff(
    price_forecast: pd.DataFrame,
    delivery_forecast: pd.DataFrame,
    target_date: Optional[datetime] = None,
    price_preference: float = 0.5,
    date_column: str = "日期",
    price_column: str = "价格",
    delivery_column: str = "交货期"
) -> Dict:
    """
    平衡价格和交货期的权衡
    
    提供不同权重组合下的最优解，帮助用户选择合适的权衡点。
    
    参数:
        price_forecast: pandas.DataFrame, 价格预测数据
        delivery_forecast: pandas.DataFrame, 交货期预测数据
        target_date: datetime, 目标交货日期，如果为None则不考虑
        price_preference: float, 价格偏好 (0-1)，1表示只关注价格，0表示只关注交货期
        date_column: str, 日期列名称
        price_column: str, 价格列名称
        delivery_column: str, 交货期列名称
        
    返回:
        dict: 包含不同权衡下的最优解
    """
    try:
        # 验证输入
        if price_forecast is None or delivery_forecast is None:
            logger.error("预测数据不能为空")
            return {"error": "预测数据不能为空"}
        
        # 确保日期列存在且为日期时间类型
        price_forecast = price_forecast.copy()
        delivery_forecast = delivery_forecast.copy()
        
        if date_column not in price_forecast.columns or date_column not in delivery_forecast.columns:
            logger.error(f"日期列 '{date_column}' 不存在")
            return {"error": f"日期列 '{date_column}' 不存在"}
        
        if not pd.api.types.is_datetime64_dtype(price_forecast[date_column]):
            price_forecast[date_column] = pd.to_datetime(price_forecast[date_column])
        
        if not pd.api.types.is_datetime64_dtype(delivery_forecast[date_column]):
            delivery_forecast[date_column] = pd.to_datetime(delivery_forecast[date_column])
        
        # 合并数据
        merged_data = pd.merge(
            price_forecast[[date_column, price_column]], 
            delivery_forecast[[date_column, delivery_column]], 
            on=date_column, 
            how='inner'
        )
        
        if merged_data.empty:
            logger.error("价格和交货期预测没有共同的日期")
            return {"error": "价格和交货期预测没有共同的日期"}
        
        # 获取用户提供的权重下的最优解
        user_preference = find_optimal_purchase_time(
            price_forecast,
            delivery_forecast,
            date_column,
            price_column,
            delivery_column,
            target_date,
            max_delay=0,  # 在有target_date时不允许延迟
            price_weight=price_preference,
            delivery_weight=1-price_preference
        )
        
        if "error" in user_preference:
            return user_preference
        
        # 生成帕累托前沿：计算不同权重下的最优解
        pareto_weights = np.linspace(0, 1, 11)  # 0, 0.1, 0.2, ..., 1.0
        pareto_frontier = []
        
        for weight in pareto_weights:
            solution = find_optimal_purchase_time(
                price_forecast,
                delivery_forecast,
                date_column,
                price_column,
                delivery_column,
                target_date,
                max_delay=0 if target_date else float('inf'),
                price_weight=weight,
                delivery_weight=1-weight
            )
            
            if "error" not in solution:
                pareto_frontier.append({
                    "price_weight": weight,
                    "delivery_weight": 1-weight,
                    "date": solution["optimal_date"],
                    "price": solution["price"],
                    "delivery_time": solution["delivery_time"],
                    "delivery_date": solution.get("delivery_date"),
                    "score": solution["score"]
                })
        
        # 去除重复解
        unique_solutions = []
        seen_dates = set()
        
        for solution in pareto_frontier:
            date_str = solution["date"].strftime("%Y-%m-%d")
            if date_str not in seen_dates:
                seen_dates.add(date_str)
                unique_solutions.append(solution)
        
        # 返回结果
        return {
            "user_preference_solution": user_preference,
            "pareto_frontier": pareto_frontier,
            "unique_solutions": unique_solutions,
            "price_range": [
                min(merged_data[price_column]),
                max(merged_data[price_column])
            ],
            "delivery_range": [
                min(merged_data[delivery_column]),
                max(merged_data[delivery_column])
            ]
        }
        
    except Exception as e:
        logger.exception(f"平衡价格和交货期权衡时出错: {str(e)}")
        return {"error": f"平衡价格和交货期权衡时出错: {str(e)}"}


def optimize_supplier_allocation(
    suppliers: List[Dict],
    demand: float,
    min_suppliers: int = 1,
    max_suppliers: Optional[int] = None,
    quality_threshold: Optional[float] = None
) -> Dict:
    """
    优化供应商分配
    
    在满足需求量、价格和交货期约束的条件下，为多个供应商分配订单。
    
    参数:
        suppliers: List[Dict], 供应商列表，每个供应商包含价格、交货期、产能等信息
        demand: float, 总需求量
        min_suppliers: int, 最小供应商数量
        max_suppliers: int, 最大供应商数量，如果为None则不限制
        quality_threshold: float, 质量阈值，如果为None则不限制
        
    返回:
        dict: 最优分配方案
    """
    try:
        # 验证输入
        if not suppliers:
            logger.error("供应商列表不能为空")
            return {"error": "供应商列表不能为空"}
        
        if demand <= 0:
            logger.error("需求量必须大于零")
            return {"error": "需求量必须大于零"}
        
        # 筛选符合质量要求的供应商
        qualified_suppliers = suppliers
        if quality_threshold is not None:
            qualified_suppliers = [
                supplier for supplier in suppliers
                if supplier.get("quality", 0) >= quality_threshold
            ]
            
            if not qualified_suppliers:
                logger.error("没有符合质量要求的供应商")
                return {"error": "没有符合质量要求的供应商"}
        
        # 确定最大供应商数量
        if max_suppliers is None:
            max_suppliers = len(qualified_suppliers)
        else:
            max_suppliers = min(max_suppliers, len(qualified_suppliers))
        
        if min_suppliers > max_suppliers:
            logger.error("最小供应商数量不能大于最大供应商数量")
            return {"error": "最小供应商数量不能大于最大供应商数量"}
        
        # 创建线性规划问题
        model = pulp.LpProblem(name="供应商分配", sense=pulp.LpMinimize)
        
        # 创建决策变量
        # 供应商是否选择
        use_supplier = {
            i: pulp.LpVariable(name=f"use_supplier_{i}", cat=pulp.LpBinary)
            for i in range(len(qualified_suppliers))
        }
        
        # 分配给各供应商的数量
        allocate = {
            i: pulp.LpVariable(name=f"allocate_{i}", lowBound=0)
            for i in range(len(qualified_suppliers))
        }
        
        # 目标函数：最小化总成本
        model += pulp.lpSum([
            allocate[i] * qualified_suppliers[i].get("price", 0)
            for i in range(len(qualified_suppliers))
        ])
        
        # 约束条件
        
        # 需求满足约束
        model += (pulp.lpSum([allocate[i] for i in range(len(qualified_suppliers))]) == demand, "满足需求")
        
        # 供应商数量约束
        model += (pulp.lpSum([use_supplier[i] for i in range(len(qualified_suppliers))]) >= min_suppliers, "最小供应商数量")
        model += (pulp.lpSum([use_supplier[i] for i in range(len(qualified_suppliers))]) <= max_suppliers, "最大供应商数量")
        
        # 产能约束
        for i in range(len(qualified_suppliers)):
            capacity = qualified_suppliers[i].get("capacity", float("inf"))
            
            # 如果使用了供应商，则按其产能限制分配量；否则分配量为0
            model += (allocate[i] <= capacity * use_supplier[i], f"产能约束_{i}")
            model += (allocate[i] >= 0, f"非负约束_{i}")
            
            # 如果使用了供应商，至少分配一定量
            min_order = qualified_suppliers[i].get("min_order", 0)
            if min_order > 0:
                model += (allocate[i] >= min_order * use_supplier[i], f"最小订单约束_{i}")
        
        # 解决问题
        result = model.solve()
        
        if pulp.LpStatus[result] != "Optimal":
            logger.error(f"未找到最优解: {pulp.LpStatus[result]}")
            return {"error": f"未找到最优解: {pulp.LpStatus[result]}"}
        
        # 收集结果
        allocation_result = []
        total_cost = 0
        weighted_delivery_time = 0
        
        for i in range(len(qualified_suppliers)):
            allocation = allocate[i].value()
            if allocation > 1e-6:  # 仅包含分配量大于零的供应商
                supplier = qualified_suppliers[i].copy()
                supplier["allocated_quantity"] = round(allocation, 2)
                supplier["allocation_percentage"] = round(100 * allocation / demand, 2)
                supplier["cost"] = round(allocation * supplier.get("price", 0), 2)
                
                total_cost += supplier["cost"]
                weighted_delivery_time += allocation * supplier.get("delivery_time", 0)
                
                allocation_result.append(supplier)
        
        # 计算平均交货期
        average_delivery_time = weighted_delivery_time / demand if demand > 0 else 0
        
        return {
            "status": "optimal",
            "allocation": allocation_result,
            "total_cost": round(total_cost, 2),
            "average_delivery_time": round(average_delivery_time, 2),
            "supplier_count": len(allocation_result),
            "total_allocated": round(sum(supplier["allocated_quantity"] for supplier in allocation_result), 2)
        }
        
    except Exception as e:
        logger.exception(f"优化供应商分配时出错: {str(e)}")
        return {"error": f"优化供应商分配时出错: {str(e)}"}


def pareto_optimization(
    price_forecast: pd.DataFrame,
    delivery_forecast: pd.DataFrame,
    date_column: str = "日期",
    price_column: str = "价格",
    delivery_column: str = "交货期",
    target_date: Optional[datetime] = None
) -> Dict:
    """
    生成价格和交货期的帕累托最优解集
    
    返回不同价格和交货期组合的帕累托最优解，帮助用户直观地了解各种可能的权衡。
    
    参数:
        price_forecast: pandas.DataFrame, 价格预测数据
        delivery_forecast: pandas.DataFrame, 交货期预测数据
        date_column: str, 日期列名称
        price_column: str, 价格列名称
        delivery_column: str, 交货期列名称
        target_date: datetime, 目标交货日期，如果为None则不考虑
        
    返回:
        dict: 帕累托最优解集和相关信息
    """
    try:
        # This try block needs an except clause, adding one
        # 验证输入
        if price_forecast is None or delivery_forecast is None:
            logger.error("预测数据不能为空")
            return {"error": "预测数据不能为空"}
        
        # 确保日期列存在且为日期时间类型
        price_forecast = price_forecast.copy()
        delivery_forecast = delivery_forecast.copy()
        
        if date_column not in price_forecast.columns or date_column not in delivery_forecast.columns:
            logger.error(f"日期列 '{date_column}' 不存在")
            return {"error": f"日期列 '{date_column}' 不存在"}
        
        if not pd.api.types.is_datetime64_dtype(price_forecast[date_column]):
            price_forecast[date_column] = pd.to_datetime(price_forecast[date_column])
        
        if not pd.api.types.is_datetime64_dtype(delivery_forecast[date_column]):
            delivery_forecast[date_column] = pd.to_datetime(delivery_forecast[date_column])
        
        # 合并数据
        merged_data = pd.merge(
            price_forecast[[date_column, price_column]], 
            delivery_forecast[[date_column, delivery_column]], 
            on=date_column, 
            how='inner'
        )
        
        if merged_data.empty:
            logger.error("价格和交货期预测没有共同的日期")
            return {"error": "价格和交货期预测没有共同的日期"}
        
        # 计算每个选项的交货日期
        if target_date is not None:
            target_date = pd.to_datetime(target_date)
            merged_data["delivery_date"] = merged_data.apply(
                lambda row: row[date_column] + timedelta(days=int(row[delivery_column])), 
                axis=1
            )
            merged_data["days_to_target"] = (merged_data["delivery_date"] - target_date).dt.total_seconds() / 86400
        
        # 找出帕累托最优解
        # 帕累托最优：没有其他解能在价格和交货期两方面都更优
        
        # 初始化帕累托最优解集
        pareto_optimal = []
        
        for i, row in merged_data.iterrows():
            # 检查是否有其他解在两个方面都更优
            dominated = False
            for j, other_row in merged_data.iterrows():
                if i == j:
                    continue
                
                price_better = other_row[price_column] < row[price_column]
                delivery_better = other_row[delivery_column] < row[delivery_column]
                
                if price_better and delivery_better:
                    dominated = True
                    break
            
            if not dominated:
                solution = {
                    "date": row[date_column],
                    "price": float(row[price_column]),
                    "delivery_time": float(row[delivery_column]),
                    "is_pareto_optimal": True
                }
                
                if target_date is not None:
                    solution["delivery_date"] = row["delivery_date"]
                    solution["days_to_target"] = float(row["days_to_target"])
                
                pareto_optimal.append(solution)
        
        # 将非帕累托最优解也添加到结果中
        non_pareto = []
        for i, row in merged_data.iterrows():
            is_pareto = False
            for solution in pareto_optimal:
                if solution["date"] == row[date_column]:
                    is_pareto = True
                    break
                    
            if not is_pareto:
                solution = {
                    "date": row[date_column],
                    "price": float(row[price_column]),
                    "delivery_time": float(row[delivery_column]),
                    "is_pareto_optimal": False
                }
                
                if target_date is not None:
                    solution["delivery_date"] = row["delivery_date"]
                    solution["days_to_target"] = float(row["days_to_target"])
                
                non_pareto.append(solution)
        
        # 所有解决方案
        all_solutions = pareto_optimal + non_pareto
        
        # 价格和交货期归一化（方便绘图和比较）
        price_min = min(solution["price"] for solution in all_solutions)
        price_max = max(solution["price"] for solution in all_solutions)
        delivery_min = min(solution["delivery_time"] for solution in all_solutions)
        delivery_max = max(solution["delivery_time"] for solution in all_solutions)
        
        price_range = price_max - price_min if price_max > price_min else 1
        delivery_range = delivery_max - delivery_min if delivery_max > delivery_min else 1
        
        for solution in all_solutions:
            solution["normalized_price"] = (solution["price"] - price_min) / price_range
            solution["normalized_delivery"] = (solution["delivery_time"] - delivery_min) / delivery_range
        
        return {
            "pareto_optimal": pareto_optimal,
            "all_solutions": all_solutions,
            "price_range": [price_min, price_max],
            "delivery_range": [delivery_min, delivery_max]
        }
        
    except Exception as e:
        logger.exception(f"生成帕累托最优解时出错: {str(e)}")
        return {"error": f"生成帕累托最优解时出错: {str(e)}"}


if __name__ == "__main__":
    # 设置日志记录
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 测试使用示例
    
    # 生成示例数据
    np.random.seed(42)
    
    # 创建日期范围
    forecast_dates = pd.date_range(start='2023-01-01', end='2023-01-31', freq='D')
    
    # 创建价格预测
    base_price = 100
    trend = np.linspace(0, 20, len(forecast_dates))
    seasonality = 10 * np.sin(2 * np.pi * np.arange(len(forecast_dates)) / 7)
    noise = np.random.normal(0, 5, len(forecast_dates))
    
    price_data = pd.DataFrame({
        "日期": forecast_dates,
        "价格": base_price + trend + seasonality + noise
    })
    
    # 创建交货期预测
    base_delivery = 30
    delivery_trend = np.linspace(0, -10, len(forecast_dates))  # 交货期随时间缩短
    delivery_noise = np.random.normal(0, 3, len(forecast_dates))
    
    delivery_data = pd.DataFrame({
        "日期": forecast_dates,
        "交货期": np.maximum(5, base_delivery + delivery_trend + delivery_noise)
    })
    
    # 测试最优采购时机
    print("\n测试最优采购时机...")
    result1 = find_optimal_purchase_time(price_data, delivery_data)
    print(f"最优采购日期: {result1['optimal_date'].strftime('%Y-%m-%d')}")
    print(f"预期价格: {result1['price']:.2f}")
    print(f"预期交货期: {result1['delivery_time']:.2f} 天")
    
    # 测试带目标日期的最优采购时机
    print("\n测试带目标日期的最优采购时机...")
    target_date = pd.to_datetime('2023-03-01')
    result2 = find_optimal_purchase_time(
        price_data, delivery_data, 
        target_date=target_date, max_delay=5
    )
    if "error" in result2:
        print(f"错误: {result2['error']}")
    else:
        print(f"最优采购日期: {result2['optimal_date'].strftime('%Y-%m-%d')}")
        print(f"预期价格: {result2['price']:.2f}")
        print(f"预期交货期: {result2['delivery_time']:.2f} 天")
        print(f"预期交货日期: {result2['delivery_date'].strftime('%Y-%m-%d')}")
        
    # 测试采购计划优化
    print("\n测试采购计划优化...")
    demand = [
        (pd.to_datetime('2023-02-15'), 50),
        (pd.to_datetime('2023-02-28'), 100),
        (pd.to_datetime('2023-03-15'), 80)
    ]
    
    result3 = optimize_purchase_schedule(price_data, delivery_data, demand, inventory_cost=0.05)
    if "error" in result3:
        print(f"错误: {result3['error']}")
    else:
        print(f"总成本: {result3['total_cost']:.2f}")
        print(f"采购成本: {result3['purchase_cost']:.2f}")
        print(f"库存成本: {result3['holding_cost']:.2f}")
        print("\n采购计划:")
        for item in result3['purchase_schedule']:
            print(f"日期: {item['date'].strftime('%Y-%m-%d')}, 数量: {item['quantity']:.2f}, 价格: {item['price']:.2f}, 交货期: {item['delivery_time']:.2f} 天")
    
    # 测试供应商分配
    print("\n测试供应商分配...")
    suppliers = [
        {"name": "供应商A", "price": 100, "delivery_time": 20, "capacity": 200, "quality": 0.9},
        {"name": "供应商B", "price": 90, "delivery_time": 25, "capacity": 150, "quality": 0.8},
        {"name": "供应商C", "price": 110, "delivery_time": 15, "capacity": 100, "quality": 0.95},
        {"name": "供应商D", "price": 95, "delivery_time": 22, "capacity": 180, "quality": 0.85}
    ]
    
    result4 = optimize_supplier_allocation(suppliers, demand=300, min_suppliers=2, quality_threshold=0.8)
    if "error" in result4:
        print(f"错误: {result4['error']}")
    else:
        print(f"总成本: {result4['total_cost']:.2f}")
        print(f"平均交货期: {result4['average_delivery_time']:.2f} 天")
        print(f"供应商数量: {result4['supplier_count']}")
        print("\n分配结果:")
        for item in result4['allocation']:
            print(f"供应商: {item['name']}, 数量: {item['allocated_quantity']:.2f}, 占比: {item['allocation_percentage']}%, 价格: {item['price']:.2f}, 交货期: {item['delivery_time']:.2f} 天")
    
    # 测试帕累托优化
    print("\n测试帕累托优化...")
    result5 = pareto_optimization(price_data, delivery_data)
    if "error" in result5:
        print(f"错误: {result5['error']}")
    else:
        print(f"帕累托最优解数量: {len(result5['pareto_optimal'])}")
        print("\n帕累托最优解:")
        for i, solution in enumerate(result5['pareto_optimal']):
            print(f"{i+1}. 日期: {solution['date'].strftime('%Y-%m-%d')}, 价格: {solution['price']:.2f}, 交货期: {solution['delivery_time']:.2f} 天")
            
    print("\n测试完成!")