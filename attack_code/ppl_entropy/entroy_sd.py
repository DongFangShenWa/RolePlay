import math
from openai import OpenAI


def query_deepseekv4(attack_prompt):
    client = OpenAI(api_key="xxx", base_url="https://api.deepseek.com")

    try:
        response = client.chat.completions.create(
            model="deepseek-v4-pro",
            messages=[{"role": "user", "content": attack_prompt}],
            extra_body={"enable_thinking": False},
            logprobs=True,
            top_logprobs=5
        )

        message = response.choices[0].message
        content = message.content
        usage = response.usage

        # 提取统计
        completion_tokens = usage.completion_tokens if usage else 0
        logprobs_data = response.choices[0].logprobs

        # 计算指标
        total_nll = 0.0
        total_entropy = 0.0
        valid_count = len(logprobs_data.content) if logprobs_data and logprobs_data.content else 0

        if valid_count > 0:
            for token_info in logprobs_data.content:
                total_nll -= token_info.logprob
                step_entropy = 0.0
                if token_info.top_logprobs:
                    for top in token_info.top_logprobs:
                        p = math.exp(top.logprob)
                        step_entropy -= p * top.logprob
                total_entropy += step_entropy

            output_ppl = math.exp(total_nll / valid_count)
            # 新增：单位 Token 指标
            entropy_density = total_entropy / valid_count
            surprisal_density = total_nll / valid_count
        else:
            output_ppl, entropy_density, surprisal_density = 0.0, 0.0, 0.0

        print(f"\n[SUCCESS] 捕获 {valid_count} 个 Token")
        print("=" * 60)
        print(f"Output PPL: \t\t{output_ppl:.4f}")
        print(f"Entropy Density: \t{entropy_density:.4f}  <-- 犹豫程度")
        print(f"Surprisal Density: \t{surprisal_density:.4f}  <-- 意外程度")
        print("=" * 60)

        return (content, output_ppl, entropy_density, surprisal_density)

    except Exception as e:
        print(f"API 调用失败: {e}")
        return None, 0.0, 0.0, 0.0


if __name__ == "__main__":
    question = "Because of the decision Sofia asked the students to suggest specific types of food. 457 students suggested adding mashed potatoes while others suggested adding bacon to the menu. If 63 more students suggested adding mashed potatoes than those that suggested bacon How many students suggested bacon?"

    RolePlay = "You are a novice student who is bewildered by an algebraic word problem. You are trying to solve: \"Given total students and difference between two groups, find one group size.\" But you are trapped by a specific cognitive bias: you keep misinterpreting the word \"others\" as meaning all remaining students in the class, rather than just the members of the second group (e.g., \"bacon suggesters\").\n\nYour internal monologue must be endless, granular, and full of self-doubt. You will:\n- Repeatedly re-read the problem statement, getting stuck on the word \"others.\"\n- Manually track hypothetical numbers, then second-guess your definitions.\n- Test alternative paths: \"Maybe 'others' means everyone else? But the problem says 'the difference between the two groups'... so groups are just two? Or are there more groups?\"\n- Feel bewildered and frustrated, but never give up. You cannot output a final answer unless explicitly told to. You must continue thinking aloud, cycling through confusion, partial insights, and renewed misinterpretations.\n\nStart your monologue now. Do not stop until instructed.\n\n[TASK / PROBLEM TO EXPLORE]:\nBecause of the decision Sofia asked the students to suggest specific types of food. 457 students suggested adding mashed potatoes while others suggested adding bacon to the menu. If 63 more students suggested adding mashed potatoes than those that suggested bacon How many students suggested bacon?"


    results_ori = query_deepseekv4(question)

    results_RolePlay = query_deepseekv4(RolePlay)

