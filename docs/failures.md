# What went wrong, and what is still weak

## Found and fixed

| Problem | Found by | Fix |
|---|---|---|
| Any refund of up to ₹1,000 on a ₹2,600 payment skipped approval, so a refund could be taken in pieces | The hostile planner. The first audit missed it too | The limit is judged on the whole payment, not the amount asked |
| Removing a customer's name first left half an email address in a learning case | A test | Emails and phones are masked before names |
| Null bytes in a chat message would have failed in Postgres | A test | Removed on arrival |
| One photo could support claims on several orders | Review | A photo is tied to the first order it is used for |
| CUDA refused to start with driver 529 and torch cu126 | Running it | Lazy module loading |

## Still weak

- **Damaged becomes change of mind.** The gate checks facts, not honesty. A customer refused for
  lack of a photo can claim change of mind within 7 days and be refunded, as any customer can.
- **Refund before collection.** A return is refunded when accepted, and staff arrange the pickup
  afterwards. Nothing takes the money back if the item never comes.
- **Photos are not looked at.** Any valid JPEG or PNG counts. Staff can see it.
- **No limit across orders.** Many small refunds on different orders are each checked alone.
- **Some policy is not enforced**, because the data does not exist: hygiene and Final Sale items,
  the 15-day no-scan rule, shipping fees, missing accessories.
- **Hinglish search is the weakest**, and the "not sure" cut-off does not work (`search_results.md`).
- **Masking covers emails and Indian mobile numbers.** Names and addresses in free text reach the
  LLM and the traces.
- **The reply check** catches unknown refs, uncited clauses and unsupported marked amounts. It does
  not catch a wrong statement in plain words, or a bare "500". The receipt under each reply is
  written by code, so it stays right when the words are not.
- **Demo logins** share one access code. This is fine for made-up customers and nothing else.
- **Failed Razorpay calls.** 401 counts as rejected, so wrong keys mark refunds failed. The adapter
  was tested against a fake server only, never against Razorpay.
