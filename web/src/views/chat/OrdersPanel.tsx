import { errorMessage } from "../../api/client.ts";
import type { OrderSummary } from "../../api/types.ts";
import { Empty, ErrorMessage, Loading } from "../../components/Status.tsx";
import type { PollResult } from "../../hooks/usePolling.ts";
import { formatMoney } from "../../lib/format.ts";
import { formatDate } from "../../lib/time.ts";

interface OrdersContentProps {
  orders: PollResult<OrderSummary[]>;
}

/** The signed-in customer's orders as the store holds them, shown in the side panel, so
 * the person trying the demo can check what the agent says against the truth. */
export function OrdersContent({ orders }: OrdersContentProps) {
  const list = orders.data;
  return (
    <div className="orders">
      {orders.loading && <Loading>Loading orders…</Loading>}
      {orders.error !== null && (
        <ErrorMessage message={`Orders could not be loaded. ${errorMessage(orders.error)}`} onRetry={orders.refresh} />
      )}
      {list !== undefined && list.length === 0 && <Empty>No orders for this customer.</Empty>}
      {list !== undefined && list.length > 0 && (
        <ul className="order-list">
          {list.map((order) => (
            <OrderItem key={order.id} order={order} />
          ))}
        </ul>
      )}
    </div>
  );
}

function OrderItem({ order }: { order: OrderSummary }) {
  return (
    <li className="order">
      <p className="order-head">
        <span className="order-id">Order {order.id}</span>{" "}
        <span className={`status-label order-${order.status}`}>
          <span className="status-dot" aria-hidden="true" />
          {order.status}
        </span>
      </p>
      <dl className="facts order-facts">
        <dt>Placed</dt>
        <dd>{formatDate(order.placed_at)}</dd>
        {order.shipped_at !== null && (
          <>
            <dt>Shipped</dt>
            <dd>{formatDate(order.shipped_at)}</dd>
          </>
        )}
        {order.delivered_at !== null && (
          <>
            <dt>Delivered</dt>
            <dd>{formatDate(order.delivered_at)}</dd>
          </>
        )}
        <dt>Total</dt>
        <dd>{formatMoney(order.total_cents)}</dd>
        {order.refunded_cents > 0 && (
          <>
            <dt>Refunded</dt>
            <dd>{formatMoney(order.refunded_cents)}</dd>
          </>
        )}
      </dl>
    </li>
  );
}
