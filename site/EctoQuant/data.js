window.EQ = {
 "baselines": {
  "rows": [
   {
    "key": "ectoquant_native",
    "label": "EctoQuant v1",
    "ppl": 8.829672993940058,
    "ppl_ratio_v1": null,
    "ppl_ci": null,
    "gib": 13.118384838104248,
    "decode_min": 13.3056,
    "decode_max": 13.893,
    "memory_gib": 14.162391152232885,
    "ttft_s": 0.7442,
    "paired_speed_vs_native": null,
    "predictions": 289618
   },
   {
    "key": "ectoquant_native [qwen3.8-27b-v2]",
    "label": "EctoQuant v2",
    "ppl": 8.640745746049253,
    "ppl_ratio_v1": 0.9786031432850946,
    "ppl_ci": [
     0.9767301860588543,
     0.9804556197311208
    ],
    "gib": 13.118384838104248,
    "decode_min": null,
    "decode_max": null,
    "memory_gib": null,
    "ttft_s": null,
    "paired_speed_vs_native": null,
    "predictions": 289618
   },
   {
    "key": "gguf:Qwen3.8-27B-UD-IQ4_XS.gguf",
    "label": "llama.cpp IQ4_XS",
    "ppl": 8.49389582185419,
    "ppl_ratio_v1": 0.9619717318731603,
    "ppl_ci": [
     0.9597631681946747,
     0.9641776528424831
    ],
    "gib": 13.367190271615982,
    "decode_min": 13.888087071225733,
    "decode_max": 13.888087071225733,
    "memory_gib": 13.961268663406372,
    "ttft_s": 0.54125,
    "paired_speed_vs_native": 0.9537078063686275,
    "predictions": 289618
   },
   {
    "key": "gguf:Qwen3.8-27B-UD-Q4_K_XL.gguf",
    "label": "llama.cpp Q4_K_XL",
    "ppl": 8.40689136939502,
    "ppl_ratio_v1": 0.9521180880837603,
    "ppl_ci": [
     0.949901816782203,
     0.9543043660769167
    ],
    "gib": 16.446604639291763,
    "decode_min": 12.515713117852659,
    "decode_max": 12.515713117852659,
    "memory_gib": 17.042188178747892,
    "ttft_s": 0.56847,
    "paired_speed_vs_native": 1.118830227076142,
    "predictions": 289618
   },
   {
    "key": "mlx:Qwen3.8-27B-4bit-mlx",
    "label": "MLX 4-bit",
    "ppl": 8.647663067141409,
    "ppl_ratio_v1": 0.9793865608699704,
    "ppl_ci": [
     0.9770184988453036,
     0.9817929847410426
    ],
    "gib": 14.093520164489746,
    "decode_min": 15.801592967879433,
    "decode_max": 15.801592967879433,
    "memory_gib": 15.019313767552376,
    "ttft_s": 0.7518117080035154,
    "paired_speed_vs_native": 0.8582148411959235,
    "predictions": 289618
   }
  ],
  "on_pareto_front": false
 },
 "v2": {
  "speed": {
   "v1": 13.8482,
   "v2": 13.6666,
   "ratio": 0.9957235618867817,
   "rounds": 9
  },
  "tamper_caught": true,
  "inspect_checks": 21014,
  "content_hashes": 2066,
  "sample": "```python\ndef is_prime(n):\n    \"\"\"Check if a number is prime.\"\"\"\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:\n        return False\n    i = 3\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 2\n    return True\n```<|im_end|>",
  "refuses_v1_cartridge": true
 },
 "gate": [
  {
   "recipe": "shipped",
   "label": "Shipped recipe",
   "gib": 1.7742919921875,
   "wiki": 0.0,
   "wiki_ci": [
    0.0,
    0.0
   ],
   "code": 0.0
  },
  {
   "recipe": "bf16",
   "label": "No quantization (bound)",
   "gib": 7.0703125,
   "wiki": -0.01384830576255669,
   "wiki_ci": [
    -0.016222564337223355,
    -0.011466631812630967
   ],
   "code": -0.019951998576176577
  },
  {
   "recipe": "repro",
   "label": "Shipped recipe, re-run",
   "gib": 1.7742919921875,
   "wiki": 0.0004046015288068361,
   "wiki_ci": [
    -0.0017225413634422981,
    0.0027332002820559254
   ],
   "code": 0.0022892735897186434
  },
  {
   "recipe": "attn_gptq",
   "label": "Calibrated attention (GPTQ)",
   "gib": 1.7742919921875,
   "wiki": -0.003988272750444222,
   "wiki_ci": [
    -0.006728767753545584,
    -0.00132902500906662
   ],
   "code": -0.005390966746406933
  },
  {
   "recipe": "gu3",
   "label": "3-bit gate/up MLP",
   "gib": 1.5667724609375,
   "wiki": 0.008268109104974108,
   "wiki_ci": [
    0.004030149907892744,
    0.012502669265758604
   ],
   "code": 0.013507075884518827
  },
  {
   "recipe": "mlp3",
   "label": "All MLP 3-bit",
   "gib": 1.4630126953125,
   "wiki": 0.01965127604334893,
   "wiki_ci": [
    0.014565740530729787,
    0.025111962591202408
   ],
   "code": 0.019024692000362498
  },
  {
   "recipe": "attn4_gu3",
   "label": "4-bit attention, 3-bit gate/up",
   "gib": 1.6705322265625,
   "wiki": 0.005844743122900509,
   "wiki_ci": [
    0.0016300188556999107,
    0.010068425905071177
   ],
   "code": 0.006672421112343674
  }
 ],
 "heal": [
  {
   "label": "All MLP 3-bit, not healed",
   "wiki_ppl": 9.314593640544112,
   "code_ppl": 2.545896369200945
  },
  {
   "label": "Healed, lr 1e-3",
   "wiki_ppl": 9.727557506251856,
   "code_ppl": 2.4716020445835514
  },
  {
   "label": "Healed, lr 1e-4",
   "wiki_ppl": 9.561873031708574,
   "code_ppl": 2.551299461257162
  }
 ],
 "step3": {
  "base_test": 0,
  "runs": [
   {
    "tag": "bfly_lr0.0003_kl0_s0",
    "arm": "bfly",
    "lr": 0.0003,
    "kl": 0.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 357331,
    "test": 23,
    "test_n": 120,
    "ood": 2,
    "ood_n": 80,
    "wiki": 0.01615361870332732,
    "code": 0.024592058373609227
   },
   {
    "tag": "bfly_lr0.001_kl0_s0",
    "arm": "bfly",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 345749,
    "test": 73,
    "test_n": 120,
    "ood": 27,
    "ood_n": 80,
    "wiki": 0.038934267431603775,
    "code": 0.06250943124161412
   },
   {
    "tag": "bfly_lr0.001_kl0_s1",
    "arm": "bfly",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 1,
    "params": 276480,
    "ecpl_bytes": 346563,
    "test": 78,
    "test_n": 120,
    "ood": 24,
    "ood_n": 80,
    "wiki": 0.03802692661700524,
    "code": 0.060466119405875096
   },
   {
    "tag": "bfly_lr0.001_kl0_s2",
    "arm": "bfly",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 2,
    "params": 276480,
    "ecpl_bytes": 346514,
    "test": 80,
    "test_n": 120,
    "ood": 25,
    "ood_n": 80,
    "wiki": 0.04033912224983993,
    "code": 0.06258928635667327
   },
   {
    "tag": "bfly_lr0.001_kl1_s0",
    "arm": "bfly",
    "lr": 0.001,
    "kl": 1.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 344840,
    "test": 60,
    "test_n": 120,
    "ood": 20,
    "ood_n": 80,
    "wiki": 0.012891544772223096,
    "code": 0.024761325050555616
   },
   {
    "tag": "bfly_lr0.001_kl4_s0",
    "arm": "bfly",
    "lr": 0.001,
    "kl": 4.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 342046,
    "test": 26,
    "test_n": 120,
    "ood": 5,
    "ood_n": 80,
    "wiki": 0.009792578726149026,
    "code": 0.007446288303558424
   },
   {
    "tag": "bfly_lr0.003_kl0_s0",
    "arm": "bfly",
    "lr": 0.003,
    "kl": 0.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 342746,
    "test": 94,
    "test_n": 120,
    "ood": 33,
    "ood_n": 80,
    "wiki": 0.11329415660663722,
    "code": 0.1504505030333838
   },
   {
    "tag": "bfly_lr0.01_kl0_s0",
    "arm": "bfly",
    "lr": 0.01,
    "kl": 0.0,
    "seed": 0,
    "params": 276480,
    "ecpl_bytes": 335632,
    "test": 91,
    "test_n": 120,
    "ood": 32,
    "ood_n": 80,
    "wiki": 0.6752006072492087,
    "code": 0.5873362929502055
   },
   {
    "tag": "lora1_lr0.0003_kl0_s0",
    "arm": "lora1",
    "lr": 0.0003,
    "kl": 0.0,
    "seed": 0,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 50,
    "test_n": 120,
    "ood": 16,
    "ood_n": 80,
    "wiki": 0.04726886565089661,
    "code": 0.15102757523720434
   },
   {
    "tag": "lora1_lr0.001_kl0_s0",
    "arm": "lora1",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 0,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 62,
    "test_n": 120,
    "ood": 19,
    "ood_n": 80,
    "wiki": 0.0882347193393982,
    "code": 0.22121086614271301
   },
   {
    "tag": "lora1_lr0.001_kl0_s1",
    "arm": "lora1",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 1,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 73,
    "test_n": 120,
    "ood": 24,
    "ood_n": 80,
    "wiki": 0.060652238609417264,
    "code": 0.29554588903417
   },
   {
    "tag": "lora1_lr0.001_kl0_s2",
    "arm": "lora1",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 2,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 74,
    "test_n": 120,
    "ood": 24,
    "ood_n": 80,
    "wiki": 0.10652133521529272,
    "code": 0.32686124346047074
   },
   {
    "tag": "lora1_lr0.001_kl1_s0",
    "arm": "lora1",
    "lr": 0.001,
    "kl": 1.0,
    "seed": 0,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 20,
    "test_n": 120,
    "ood": 7,
    "ood_n": 80,
    "wiki": 0.0250551836934525,
    "code": 0.022056487001788083
   },
   {
    "tag": "lora1_lr0.003_kl0_s0",
    "arm": "lora1",
    "lr": 0.003,
    "kl": 0.0,
    "seed": 0,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 0,
    "test_n": 120,
    "ood": 0,
    "ood_n": 80,
    "wiki": 62220.71454100252,
    "code": 42785.70638123245
   },
   {
    "tag": "lora1_lr0.01_kl0_s0",
    "arm": "lora1",
    "lr": 0.01,
    "kl": 0.0,
    "seed": 0,
    "params": 270336,
    "ecpl_bytes": null,
    "test": 0,
    "test_n": 120,
    "ood": 0,
    "ood_n": 80,
    "wiki": 2215559.887419683,
    "code": 1858689.7551139107
   },
   {
    "tag": "lora1d_lr0.0003_kl0_s0",
    "arm": "lora1d",
    "lr": 0.0003,
    "kl": 0.0,
    "seed": 0,
    "params": 225280,
    "ecpl_bytes": null,
    "test": 75,
    "test_n": 120,
    "ood": 25,
    "ood_n": 80,
    "wiki": 0.05994742584563695,
    "code": 0.1753833808341152
   },
   {
    "tag": "lora1d_lr0.001_kl0_s0",
    "arm": "lora1d",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 0,
    "params": 225280,
    "ecpl_bytes": null,
    "test": 81,
    "test_n": 120,
    "ood": 26,
    "ood_n": 80,
    "wiki": 0.18914733947185214,
    "code": 0.5269703621095136
   },
   {
    "tag": "lora1d_lr0.001_kl0_s1",
    "arm": "lora1d",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 1,
    "params": 225280,
    "ecpl_bytes": null,
    "test": 92,
    "test_n": 120,
    "ood": 30,
    "ood_n": 80,
    "wiki": 0.24088034838751327,
    "code": 0.7316538445320899
   },
   {
    "tag": "lora1d_lr0.001_kl0_s2",
    "arm": "lora1d",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 2,
    "params": 225280,
    "ecpl_bytes": null,
    "test": 98,
    "test_n": 120,
    "ood": 35,
    "ood_n": 80,
    "wiki": 0.1473918970427328,
    "code": 0.53824694610208
   },
   {
    "tag": "lora1d_lr0.001_kl1_s0",
    "arm": "lora1d",
    "lr": 0.001,
    "kl": 1.0,
    "seed": 0,
    "params": 225280,
    "ecpl_bytes": null,
    "test": 81,
    "test_n": 120,
    "ood": 31,
    "ood_n": 80,
    "wiki": 0.012313724758648004,
    "code": 0.003917481650347776
   },
   {
    "tag": "lora4_lr0.0003_kl0_s0",
    "arm": "lora4",
    "lr": 0.0003,
    "kl": 0.0,
    "seed": 0,
    "params": 2703360,
    "ecpl_bytes": null,
    "test": 102,
    "test_n": 120,
    "ood": 32,
    "ood_n": 80,
    "wiki": 0.1061212797918678,
    "code": 0.2882136610154544
   },
   {
    "tag": "lora4_lr0.001_kl0_s0",
    "arm": "lora4",
    "lr": 0.001,
    "kl": 0.0,
    "seed": 0,
    "params": 2703360,
    "ecpl_bytes": null,
    "test": 0,
    "test_n": 120,
    "ood": 0,
    "ood_n": 80,
    "wiki": 180155.1734860627,
    "code": 152081.39130469188
   },
   {
    "tag": "lora4_lr0.003_kl0_s0",
    "arm": "lora4",
    "lr": 0.003,
    "kl": 0.0,
    "seed": 0,
    "params": 2703360,
    "ecpl_bytes": null,
    "test": 0,
    "test_n": 120,
    "ood": 0,
    "ood_n": 80,
    "wiki": 47970.460112581684,
    "code": 35138.590870635315
   }
  ],
  "native": {
   "bfly_lr0.001_kl0_s0": {
    "mode": "cartridge",
    "splits": {
     "test": {
      "n": 40,
      "exact": 26,
      "exec": 29,
      "mean_prompt_tokens": 102.975
     },
     "ood": {
      "n": 40,
      "exact": 10,
      "exec": 13,
      "mean_prompt_tokens": 272.15
     }
    }
   },
   "incontext": {
    "mode": "incontext",
    "splits": {
     "test": {
      "n": 40,
      "exact": 40,
      "exec": 40,
      "mean_prompt_tokens": 1421.975
     },
     "ood": {
      "n": 40,
      "exact": 29,
      "exec": 32,
      "mean_prompt_tokens": 1591.15
     }
    }
   }
  }
 },
 "mtp": {
  "general": {
   "prompts": 11,
   "identical": true,
   "acceptance": 0.8538175046554934,
   "plain": 13.331199999999999,
   "mtp": 19.189549999999997,
   "speedup": 1.444984162622696,
   "speedup_min": 1.2543851891158868,
   "speedup_max": 1.5813607231392468,
   "ttft_plain": 0.4442,
   "ttft_mtp": 0.4544
  },
  "cartridge": {
   "prompts": 13,
   "identical": true,
   "acceptance": 0.8942652329749103,
   "plain": 13.2649,
   "mtp": 19.7449,
   "speedup": 1.497318019453974,
   "speedup_min": 1.2484556652603833,
   "speedup_max": 1.5749202183184705,
   "ttft_plain": 1.8710499999999999,
   "ttft_mtp": 1.9033
  },
  "head_mib": 215.221435546875,
  "params": 424699392
 },
 "lossless": {
  "stored_bpw": 3.7343573988735277,
  "entropy_bpw": 3.4698846482307446,
  "file_gib": 13.11823832988739,
  "floor_gib": 12.096086005818107
 },
 "vision": [
  {
   "image": "red_circle.png",
   "answer": "Red circle",
   "pass": true,
   "no_image": "Red circle"
  },
  {
   "image": "text_code.png",
   "answer": "QX41",
   "pass": false,
   "no_image": "10. 100"
  },
  {
   "image": "count_squares.png",
   "answer": "5",
   "pass": true,
   "no_image": "0"
  },
  {
   "image": "green_triangle.png",
   "answer": "Green triangle",
   "pass": true,
   "no_image": "Red circle"
  },
  {
   "image": "bar_chart.png",
   "answer": "C",
   "pass": true,
   "no_image": "C"
  }
 ],
 "trainer": {
  "held_out_token_acc_before": 0.8070921095028777,
  "held_out_token_acc_after": 0.8423152154694323,
  "train_seconds": 117.97753310203552,
  "total_seconds": 448.0508370399475
 },
 "tasks": [
  {
   "key": "mmlu_pro",
   "label": "MMLU-Pro",
   "what": "hard multiple choice, 14 subjects, up to 10 options",
   "items": 1000,
   "accuracy": 0.617,
   "ci": [
    0.587,
    0.647
   ],
   "by_group": {
    "biology": 0.8611111111111112,
    "business": 0.4583333333333333,
    "chemistry": 0.3333333333333333,
    "computer science": 0.6666666666666666,
    "economics": 0.7638888888888888,
    "engineering": 0.3611111111111111,
    "health": 0.7464788732394366,
    "history": 0.704225352112676,
    "law": 0.6197183098591549,
    "math": 0.4225352112676056,
    "other": 0.6901408450704225,
    "philosophy": 0.7183098591549296,
    "physics": 0.4507042253521127,
    "psychology": 0.8450704225352113
   },
   "truncated": null,
   "tok_s": null,
   "acceptance": null,
   "median_new_tokens": null
  },
  {
   "key": "global_mmlu",
   "label": "Global-MMLU",
   "what": "multiple choice in German, Spanish, Chinese, Japanese and Arabic",
   "items": 750,
   "accuracy": 0.736,
   "ci": [
    0.704,
    0.768
   ],
   "by_group": {
    "ar": 0.7266666666666667,
    "de": 0.7266666666666667,
    "es": 0.7733333333333333,
    "ja": 0.7266666666666667,
    "zh": 0.7266666666666667
   },
   "truncated": null,
   "tok_s": null,
   "acceptance": null,
   "median_new_tokens": null
  },
  {
   "key": "gsm8k",
   "label": "GSM8K",
   "what": "school maths word problems, written answer",
   "items": 200,
   "accuracy": 0.875,
   "ci": [
    0.825,
    0.92
   ],
   "by_group": null,
   "truncated": 0.115,
   "tok_s": 19.79635,
   "acceptance": 0.959140332993544,
   "median_new_tokens": 331.5
  },
  {
   "key": "humaneval",
   "label": "HumanEval",
   "what": "Python functions, run against hidden tests",
   "items": 164,
   "accuracy": 0.9390243902439024,
   "ci": [
    0.9024390243902439,
    0.975609756097561
   ],
   "by_group": null,
   "truncated": 0.024390243902439025,
   "tok_s": 20.284599999999998,
   "acceptance": 0.9785979687887045,
   "median_new_tokens": 201.5
  }
 ],
 "longctx": {
  "exact": [
   {
    "n": 4096,
    "tok_s": 63.67294870641134,
    "first_token_s": 63.3393,
    "retrieved": 5,
    "of": 5
   },
   {
    "n": 8192,
    "tok_s": 48.00177622515543,
    "first_token_s": 169.3479,
    "retrieved": 5,
    "of": 5
   },
   {
    "n": 16384,
    "tok_s": 28.92189263759651,
    "first_token_s": 564.313,
    "retrieved": 5,
    "of": 5
   }
  ],
  "fast": [
   {
    "n": 4096,
    "tok_s": 71.9387245458567,
    "first_token_s": 56.0616,
    "retrieved": 5,
    "of": 5
   },
   {
    "n": 8192,
    "tok_s": 51.27545243695592,
    "first_token_s": 158.5403,
    "retrieved": 5,
    "of": 5
   },
   {
    "n": 16384,
    "tok_s": 30.07645153152748,
    "first_token_s": 542.6837,
    "retrieved": 5,
    "of": 5
   }
  ],
  "llama": [
   {
    "n": 512,
    "tok_s": 122.146238,
    "samples": 1
   },
   {
    "n": 4096,
    "tok_s": 105.82863,
    "samples": 1
   },
   {
    "n": 8192,
    "tok_s": 104.343463,
    "samples": 1
   },
   {
    "n": 16384,
    "tok_s": 99.819571,
    "samples": 1
   }
  ],
  "llama_file": "Qwen3.8-27B-UD-Q4_K_XL.gguf",
  "retrieved": 1.0,
  "items": 15
 },
 "embed4": {
  "saves_gib": 0.518498420715332,
  "saves_gib_g128": 0.5555009841918945,
  "wiki_ratio": 1.00026217482746,
  "wiki_ci": [
   1.000082929741888,
   1.0004430728616007
  ],
  "code_ratio": 1.002458424973861,
  "code_ci": [
   1.0007768614272463,
   1.0042344238582441
  ],
  "code_ratio_g128": 1.003777750140663,
  "code_ci_g128": [
   1.0011581168364698,
   1.0064345572510716
  ],
  "tasks": [
   {
    "label": "MMLU-Pro",
    "base": 0.617,
    "other": 0.612,
    "diff_ci": [
     -0.012,
     0.002
    ],
    "gained": 4,
    "lost": 9
   },
   {
    "label": "Global-MMLU",
    "base": 0.736,
    "other": 0.736,
    "diff_ci": [
     -0.008,
     0.006666666666666667
    ],
    "gained": 4,
    "lost": 4
   },
   {
    "label": "GSM8K",
    "base": 0.875,
    "other": 0.875,
    "diff_ci": [
     -0.02,
     0.02
    ],
    "gained": 2,
    "lost": 2
   },
   {
    "label": "HumanEval",
    "base": 0.9390243902439024,
    "other": 0.9390243902439024,
    "diff_ci": [
     -0.018292682926829267,
     0.018292682926829267
    ],
    "gained": 1,
    "lost": 1
   }
  ],
  "rawtext_ratio": 0.9998230048743725,
  "rawtext_ci": [
   0.9989468556121205,
   1.000577536926156
  ],
  "rawtext_tokens": 90431
 },
 "qwen4": {
  "ref_ppl": 7.882191881128717,
  "windows": 32,
  "seq": 512,
  "ours": {
   "gib": 30.39239297993481,
   "ppl": 8.165921655616687,
   "kl": 0.16041338933657293,
   "top1": 0.843383072407045
  },
  "community": {
   "gib": 29.95,
   "ppl": 9.973693517686415,
   "kl": 0.42073589575034065,
   "top1": 0.7532411937377691
  },
  "ablation": [
   {
    "restored_to_bf16": "none (as downloaded)",
    "ppl": 9.973693517686415,
    "kl": 0.42073589575034065,
    "top1": 0.7532411937377691
   },
   {
    "restored_to_bf16": "hyper_connection (242 modules)",
    "ppl": 8.231040335873102,
    "kl": 0.18722612843821426,
    "top1": 0.8182485322896281
   },
   {
    "restored_to_bf16": "embed_tokens, lm_head",
    "ppl": 9.769615399149888,
    "kl": 0.39940770591541747,
    "top1": 0.768162915851272
   },
   {
    "restored_to_bf16": "ple key/value proj, DeltaNet in_proj_a/b (62 modules)",
    "ppl": 9.925274734665368,
    "kl": 0.4160319960980499,
    "top1": 0.7538527397260274
   },
   {
    "restored_to_bf16": "all of the above (306 modules)",
    "ppl": 8.211741533765611,
    "kl": 0.16630063901442138,
    "top1": 0.8434442270058709
   }
  ],
  "speed": [
   {
    "n": 128,
    "prefill": 525.8,
    "decode": 35.97,
    "ttft": 0.243
   },
   {
    "n": 512,
    "prefill": 653.3,
    "decode": 38.71,
    "ttft": 0.784
   },
   {
    "n": 2048,
    "prefill": 664.9,
    "decode": 32.93,
    "ttft": 3.08
   },
   {
    "n": 4096,
    "prefill": 639.5,
    "decode": 34.92,
    "ttft": 6.405
   }
  ],
  "peak_gib": 25.47,
  "community_speed": [
   {
    "n": 128,
    "prefill": 260.8,
    "decode": 40.87,
    "ttft": 0.491
   },
   {
    "n": 512,
    "prefill": 372.1,
    "decode": 44.82,
    "ttft": 1.376
   },
   {
    "n": 2048,
    "prefill": 279.3,
    "decode": 41.99,
    "ttft": 7.332
   },
   {
    "n": 4096,
    "prefill": 358.1,
    "decode": 39.92,
    "ttft": 11.438
   }
  ],
  "community_peak_gib": 23.62,
  "vision_mib": 855.153751373291,
  "mtp_mib": 492.1205987930298,
  "vision_check": {
   "shape_ours": [
    196,
    2048
   ],
   "shape_ref": [
    196,
    2048
   ],
   "rel_error": 4.430750323081156e-06,
   "cosine": 0.9999998807907104,
   "max_abs": 6.631016731262207e-06
  },
  "vision": [
   {
    "image": "red_circle.png",
    "question": "Describe this image in one sentence.",
    "answer": "The image shows a simple, flat design of a red circle centered on a white background. The circle is solid in color with no additional details or textures, and the overall composition is minimalistic and clean.",
    "pass": true,
    "decode_tok_s": 20.52,
    "prefill_s": 14.57
   },
   {
    "image": "red_circle.png",
    "question": "What shape is in this image, and what color is it? Answer in a few words.",
    "answer": "circle",
    "pass": false,
    "decode_tok_s": 31.33,
    "prefill_s": 0.58
   },
   {
    "image": "count_squares.png",
    "question": "How many blue squares are in the image? Reply with a number only.",
    "answer": "5",
    "pass": true,
    "decode_tok_s": 32.49,
    "prefill_s": 0.54
   },
   {
    "image": "text_code.png",
    "question": "What text is written in the image? Reply with the text only.",
    "answer": "QX4171",
    "pass": false,
    "decode_tok_s": 31.61,
    "prefill_s": 0.41
   }
  ],
  "mtp": {
   "plain": {
    "prompt_tokens": 34,
    "ttft_s": 0.118,
    "prefill_tok_s": 288.8,
    "new_tokens": 256,
    "decode_tok_s": 34.27
   },
   "k1": {
    "prompt_tokens": 34,
    "prefill_s": 0.12,
    "new_tokens": 256,
    "decode_tok_s": 41.47,
    "drafts_per_pass": 1,
    "acceptance": 0.803,
    "tokens_per_pass": 1.8,
    "same_tokens_as_plain": 14,
    "speedup": 1.21
   }
  },
  "layers_checked": 40,
  "layer_max_rel_err": 0.010276800021529198
 }
};
